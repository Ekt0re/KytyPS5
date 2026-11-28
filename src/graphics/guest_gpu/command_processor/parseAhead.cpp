#include "graphics/guest_gpu/command_processor/parseAhead.h"

#include "graphics/guest_gpu/pm4.h"

#include <chrono>

namespace Libs::Graphics {

namespace {

bool IsOpcodeOp(uint32_t opcode, AheadOpKind& kind) {
	switch (opcode) {
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_MULTI_INST:
		case Pm4::IT_DRAW_INDEX_AUTO: kind = AheadOpKind::Draw; return true;
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI: kind = AheadOpKind::DrawIndirect; return true;
		case Pm4::IT_DISPATCH_DIRECT: kind = AheadOpKind::Dispatch; return true;
		case Pm4::IT_DISPATCH_INDIRECT: kind = AheadOpKind::DispatchIndirect; return true;
		default: return false;
	}
}

bool CompareValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: return false;
	}
}

uint64_t Address(uint32_t lo, uint32_t hi) {
	return lo | (static_cast<uint64_t>(hi) << 32u);
}

} // namespace

// The draw/dispatch packet test the command thread uses too (ProcessPm4's ordinals).
bool ParseAheadIsOp(uint32_t opcode) {
	AheadOpKind kind {};
	return IsOpcodeOp(opcode, kind);
}

ParseAhead::ParseAhead(AheadFeed& feed, ParseAheadHooks hooks, bool thread)
    : m_feed(feed), m_hooks(std::move(hooks)) {
	if (thread) {
		m_thread = std::thread([this] { Run(); });
	}
}

ParseAhead::~ParseAhead() {
	{
		std::scoped_lock lock(m_mutex);
		m_stop = true;
	}
	m_work.notify_all();
	m_feed.Stop();
	if (m_thread.joinable()) m_thread.join();
}

void ParseAhead::Submit(uint32_t queue, uint64_t submission_id, std::span<const uint32_t> commands,
                        bool feed) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push_back({.reset = false, .feed = feed, .queue = queue,
		                  .submission_id = submission_id, .commands = commands});
	}
	m_work.notify_one();
}

void ParseAhead::ResetQueue(uint32_t queue) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push_back({.reset = true, .queue = queue});
	}
	m_work.notify_one();
}

void ParseAhead::Drain() {
	if (!m_thread.joinable()) {
		for (;;) {
			Job job;
			{
				std::scoped_lock lock(m_mutex);
				if (m_jobs.empty()) return;
				job = m_jobs.front();
				m_jobs.pop_front();
			}
			ParseJob(job);
		}
	}
	std::unique_lock lock(m_mutex);
	m_idle.wait(lock, [&] { return m_stop || (m_jobs.empty() && !m_busy); });
}

void ParseAhead::Run() {
#if defined(__linux__)
	pthread_setname_np(pthread_self(), "kyty_parse_ahead");
#endif
	for (;;) {
		Job job;
		{
			std::unique_lock lock(m_mutex);
			m_busy = false;
			if (m_jobs.empty()) m_idle.notify_all();
			m_work.wait(lock, [&] { return m_stop || !m_jobs.empty(); });
			if (m_stop) {
				m_idle.notify_all();
				return;
			}
			job = m_jobs.front();
			m_jobs.pop_front();
			m_busy = true;
		}
		const auto start = std::chrono::steady_clock::now();
		ParseJob(job);
		m_busy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                              std::chrono::steady_clock::now() - start)
		                                              .count()),
		                    std::memory_order_relaxed);
	}
}

AheadState& ParseAhead::State(uint32_t queue) {
	auto& state = m_states[queue % AheadFeed::QueueCount];
	if (state == nullptr) state = m_hooks.make_state(queue);
	return *state;
}

void ParseAhead::ParseJob(const Job& job) {
	auto& state = State(job.queue);
	if (job.reset) {
		state.Reset();
		return;
	}
	m_submissions.fetch_add(1, std::memory_order_relaxed);
	const auto stop = Walk(job, state);
	m_stops[static_cast<size_t>(stop)].fetch_add(1, std::memory_order_relaxed);
}

AheadStop ParseAhead::Walk(const Job& job, AheadState& state) {
	struct Cursor {
		std::vector<uint32_t> data;
		size_t                offset  = 0;
		uint64_t              address = 0; // guest address of data[0]
	};
	uint64_t budget = MaxDwords;
	auto     copy   = [&](uint64_t address, uint64_t dwords, std::vector<uint32_t>& out) {
        if (address == 0 || dwords == 0 || dwords > budget) return false;
        budget -= dwords;
        out.resize(dwords);
        m_dwords.fetch_add(dwords, std::memory_order_relaxed);
        return m_hooks.read(address, out.data(), dwords * 4u);
	};
	std::vector<Cursor> stack;
	stack.emplace_back();
	stack.back().address = reinterpret_cast<uint64_t>(job.commands.data());
	if (!copy(reinterpret_cast<uint64_t>(job.commands.data()), job.commands.size(), stack.back().data)) {
		return AheadStop::Unreadable;
	}
	uint32_t ordinal     = 0;
	bool     speculative = false;
	uint64_t packets     = 0;
	while (!stack.empty()) {
		auto& cursor = stack.back();
		if (cursor.offset >= cursor.data.size()) {
			stack.pop_back();
			continue;
		}
		const uint32_t* packet = cursor.data.data() + cursor.offset;
		const auto      remaining = cursor.data.size() - cursor.offset;
		const uint32_t  header = packet[0];
		if (header == 0x80000000u || Pm4::PacketSizeDw(header) == 1u) {
			cursor.offset++;
			continue;
		}
		if ((header >> 30u) != 3u || remaining < 2) return AheadStop::Malformed;
		const uint32_t length = KYTY_PM4_LEN(header);
		if (length > remaining) return AheadStop::Malformed;
		const uint32_t opcode = (header >> 8u) & 0xffu;
		const std::span<const uint32_t> body(packet + 1, length - 1);
		packets++;
		AheadOpKind kind {};
		if (IsOpcodeOp(opcode, kind)) {
			AheadOp op;
			op.submission_id = job.submission_id;
			op.ordinal       = ordinal++;
			op.queue         = job.queue;
			op.kind          = kind;
			op.opcode        = static_cast<uint8_t>(opcode);
			op.speculative   = speculative;
			op.feed          = job.feed;
			op.packet_hash   = AheadPacketHash(packet, length);
			op.regs          = state.Snapshot();
			if (opcode == Pm4::IT_DISPATCH_DIRECT && body.size() >= 4) {
				op.groups             = {body[0], body[1], body[2]};
				op.dispatch_initiator = body[3];
			} else if (opcode == Pm4::IT_DISPATCH_INDIRECT) {
				if (header == 0xc0021600u && body.size() >= 3) {
					op.indirect_args      = Address(body[0], body[1]);
					op.dispatch_initiator = body[2];
				} else if (body.size() >= 2) {
					const auto base       = op.regs != nullptr ? op.regs->dispatch_indirect_args_base : 0;
					op.indirect_args      = base != 0 ? base + body[0] : 0;
					op.dispatch_initiator = body[1];
				}
			} else if (kind == AheadOpKind::DrawIndirect && !body.empty()) {
				const auto base  = op.regs != nullptr ? op.regs->draw_indirect_args_base : 0;
				op.indirect_args = base != 0 ? base + body[0] : 0;
			}
			if (speculative) m_speculative.fetch_add(1, std::memory_order_relaxed);
			m_ops.fetch_add(1, std::memory_order_relaxed);
			AheadOp copy_for_sink;
			const bool sink = static_cast<bool>(m_hooks.on_op);
			if (sink) copy_for_sink = op;
			if (m_feed.Push(std::move(op)) && sink) m_hooks.on_op(copy_for_sink, job.feed);
			cursor.offset += length;
			continue;
		}
		switch (opcode) {
			case Pm4::IT_INDIRECT_BUFFER: {
				if (length == 4u) {
					const uint64_t address = Address(body[0] & ~0x3u, body[1]);
					const uint32_t dwords  = body[2] & 0xfffffu;
					const bool     chain   = (body[2] & (1u << 20u)) != 0;
					cursor.offset += length;
					if (dwords == 0) break;
					Cursor next;
					next.address = address;
					if (!copy(address, dwords, next.data)) return AheadStop::Unreadable;
					if (chain) {
						stack.back() = std::move(next);
					} else {
						if (stack.size() >= MaxDepth) return AheadStop::Depth;
						stack.push_back(std::move(next));
					}
					break;
				}
				if (length != 14u) return AheadStop::Malformed;
				// A branch: decided from memory now, chained like the command processor does.
				const uint64_t compare_address = Address(body[1] & 0xfffffff8u, body[2]);
				const uint64_t mask      = Address(body[3], body[4]);
				const uint64_t reference = Address(body[5], body[6]);
				const uint32_t mode      = body[0] & 0x3u;
				const uint32_t function  = (body[0] >> 8u) & 0x7u;
				uint64_t       value     = 0;
				if (!m_hooks.read(compare_address, &value, sizeof(value))) return AheadStop::Unreadable;
				speculative = true;
				cursor.offset += length;
				uint64_t target = 0;
				uint32_t dwords = 0;
				if (CompareValue(value, reference, mask, function)) {
					target = Address(body[7] & 0xfffffffcu, body[8]);
					dwords = body[9] & 0xfffffu;
				} else if (mode == 2) {
					target = Address(body[10] & 0xfffffffcu, body[11]);
					dwords = body[12] & 0xfffffu;
				}
				if (target != 0 && dwords != 0) {
					Cursor next;
					next.address = target;
					if (!copy(target, dwords, next.data)) return AheadStop::Unreadable;
					stack.back() = std::move(next);
				}
				break;
			}
			case Pm4::IT_COND_EXEC: {
				if (body.size() < 4) return AheadStop::Malformed;
				const uint64_t address = Address(body[0] & 0xfffffffcu, body[1]);
				const uint32_t count   = body[3] & 0x3fffu;
				uint32_t       value   = 0;
				if (!m_hooks.read(address, &value, sizeof(value))) return AheadStop::Unreadable;
				speculative = true;
				cursor.offset += length;
				if (value == 0) cursor.offset += count;
				break;
			}
			case Pm4::IT_REWIND:
				// The guest patches what follows and then releases the rewind.
				if (body.empty()) return AheadStop::Malformed;
				if ((body[0] & 0x80000000u) == 0) {
					// Wait (bounded) for the release, then read the rest of the buffer again.
					if (!WaitRewind(cursor.address + (cursor.offset + 1) * 4u)) return AheadStop::Rewind;
					const uint64_t rest_dwords = cursor.data.size() - cursor.offset;
					std::vector<uint32_t> rest;
					if (!m_hooks.read(cursor.address + cursor.offset * 4u, (rest.resize(rest_dwords), rest.data()),
					                  rest_dwords * 4u)) {
						return AheadStop::Unreadable;
					}
					std::copy(rest.begin(), rest.end(), cursor.data.begin() + static_cast<ptrdiff_t>(cursor.offset));
				}
				cursor.offset += length;
				break;
			default:
				if (!state.Apply(header, body)) return AheadStop::Error;
				cursor.offset += length;
				break;
		}
	}
	m_packets.fetch_add(packets, std::memory_order_relaxed);
	return AheadStop::None;
}

bool ParseAhead::WaitRewind(uint64_t address) {
	if (m_rewind_wait.count() <= 0) return false;
	const auto start    = std::chrono::steady_clock::now();
	const auto deadline = start + m_rewind_wait;
	m_rewind_waits.fetch_add(1, std::memory_order_relaxed);
	bool released = false;
	for (;;) {
		uint32_t value = 0;
		if (!m_hooks.read(address, &value, sizeof(value))) break;
		if ((value & 0x80000000u) != 0) {
			released = true;
			break;
		}
		{
			std::scoped_lock lock(m_mutex);
			if (m_stop) break;
		}
		if (std::chrono::steady_clock::now() >= deadline) break;
		std::this_thread::sleep_for(std::chrono::microseconds(100));
	}
	m_rewind_wait_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                                     std::chrono::steady_clock::now() - start)
	                                                     .count()),
	                           std::memory_order_relaxed);
	return released;
}

ParseAhead::Stats ParseAhead::GetStats() const {
	Stats stats;
	stats.submissions = m_submissions.load(std::memory_order_relaxed);
	stats.packets     = m_packets.load(std::memory_order_relaxed);
	stats.ops         = m_ops.load(std::memory_order_relaxed);
	stats.speculative = m_speculative.load(std::memory_order_relaxed);
	stats.dwords      = m_dwords.load(std::memory_order_relaxed);
	stats.busy_ns     = m_busy_ns.load(std::memory_order_relaxed);
	stats.rewind_waits   = m_rewind_waits.load(std::memory_order_relaxed);
	stats.rewind_wait_ns = m_rewind_wait_ns.load(std::memory_order_relaxed);
	for (size_t i = 0; i < stats.stops.size(); i++) stats.stops[i] = m_stops[i].load(std::memory_order_relaxed);
	return stats;
}

} // namespace Libs::Graphics
