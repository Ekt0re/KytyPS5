#include "graphics/guest_gpu/command_processor/parseAheadRuntime.h"

#include "common/assert.h"
#include "common/runtimeToggles.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/parseAhead.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/pm4.h"
#include "kernel/memory.h"

#include <chrono>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace Libs::Graphics {

// The register state of a queue on a command processor that never runs commands: register
// packets go through the command processor's own handlers (as the translate-ahead prescan does).
class ParseAheadShadow final: public AheadState {
public:
	ParseAheadShadow(RenderContext& renderer, uint32_t queue)
	    : m_cp(std::make_unique<CommandProcessor>(
	          renderer, queue == 0 ? 0 : static_cast<int>(0x20 + queue - 1))) {}

	void Reset() override {
		m_cp->Reset();
		m_dirty = true;
	}

	bool Apply(uint32_t header, std::span<const uint32_t> body) override {
		const uint32_t opcode = (header >> 8u) & 0xffu;
		if (!Affects(header, body)) return true;
		m_dirty = true;
		std::jmp_buf recover;
		auto* const  previous = Common::g_dbg_recover;
		if (setjmp(recover) != 0) {
			Common::g_dbg_recover = previous;
			return false;
		}
		Common::g_dbg_recover = &recover;
		const auto size = static_cast<uint32_t>(body.size() + 1);
		switch (opcode) {
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT: {
				// The handlers read the register list through its address: give them a copy.
				if (body.size() < 4) break;
				const uint64_t address = (body[0] & 0xfffffffcu) | (static_cast<uint64_t>(body[1]) << 32u);
				const uint32_t pairs   = body[3] & 0x3fffu;
				if (pairs == 0) break;
				m_list.resize(uint64_t {pairs} * 2u);
				if (!LibKernel::Memory::CopySparseMemory(address, m_list.data(), m_list.size() * 4u)) {
					Common::g_dbg_recover = previous;
					return false;
				}
				std::array<uint32_t, 8> local {};
				std::copy_n(body.begin(), std::min<size_t>(body.size(), local.size()), local.begin());
				const auto host = reinterpret_cast<uint64_t>(m_list.data());
				local[0]        = static_cast<uint32_t>(host & 0xfffffffcu);
				local[1]        = static_cast<uint32_t>(host >> 32u);
				g_cp_op_func[opcode](*m_cp, header & ~1u, local.data(), size, size);
				break;
			}
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
				if (!body.empty() && body[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2 &&
				    (KYTY_PM4_R(header) == 1u || m_cp->IsAsyncComputeQueue())) {
					if (body.size() >= 2 && (body[1] & 0xff000000u) == Pm4::USERDATA_TAG_RESET_QUEUE) {
						m_cp->ResetQueue(body[1]);
					}
					break; // flips, flip waits and driver data: no registers
				}
				g_cp_op_func[opcode](*m_cp, header & ~1u, body.data(), size, size);
				break;
			case Pm4::IT_NOP: g_cp_op_custom_func[Pm4::R_CONTEXT_STATE](*m_cp, header & ~1u, body.data(), size, size); break;
			default: g_cp_op_func[opcode](*m_cp, header & ~1u, body.data(), size, size); break;
		}
		Common::g_dbg_recover = previous;
		return true;
	}

	std::shared_ptr<const AheadRegs> Snapshot() override {
		if (m_dirty || m_snapshot == nullptr) {
			auto regs                         = std::make_shared<AheadRegs>();
			regs->ctx                         = m_cp->m_ctx;
			regs->ucfg                        = m_cp->m_ucfg;
			regs->sh                          = m_cp->m_sh_ctx;
			regs->index_base_addr             = m_cp->m_index_base_addr;
			regs->index_type_and_size         = m_cp->m_index_type_and_size;
			regs->index_buffer_size           = m_cp->m_index_buffer_size;
			regs->num_instances               = m_cp->m_num_instances;
			regs->draw_indirect_args_base     = m_cp->m_draw_indirect_args_base_addr;
			regs->dispatch_indirect_args_base = m_cp->m_dispatch_indirect_args_base_addr;
			m_snapshot                        = std::move(regs);
			m_dirty                           = false;
		}
		return m_snapshot;
	}

private:
	// Register and draw-state packets; the rest (labels, waits, writes, markers) leave the
	// registers alone.
	static bool Affects(uint32_t header, std::span<const uint32_t> body) {
		switch ((header >> 8u) & 0xffu) {
			case Pm4::IT_SET_CONTEXT_REG:
			case Pm4::IT_SET_SH_REG:
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT:
			case Pm4::IT_CLEAR_STATE:
			case Pm4::IT_INDEX_TYPE:
			case Pm4::IT_INDEX_BASE:
			case Pm4::IT_INDEX_BUFFER_SIZE:
			case Pm4::IT_NUM_INSTANCES:
			case Pm4::IT_SET_BASE: return !body.empty();
			case Pm4::IT_NOP: return !body.empty() && KYTY_PM4_R(header) == Pm4::R_CONTEXT_STATE;
			default: return false;
		}
	}

	std::unique_ptr<CommandProcessor> m_cp;
	std::shared_ptr<const AheadRegs>  m_snapshot;
	std::vector<uint32_t>             m_list;
	bool                              m_dirty = true;
};

namespace ParseAheadRuntime {

namespace {

Mode EnvMode() {
	const char* value = std::getenv("KYTY_PARSE_AHEAD");
	if (value == nullptr) return Mode::Off;
	if (std::strcmp(value, "1") == 0) return Mode::On;
	if (std::strcmp(value, "verify") == 0) return Mode::Verify;
	if (std::strcmp(value, "feed") == 0) return Mode::Feed;
	return Mode::Off;
}

struct ExecStats {
	uint64_t ops = 0, found = 0, behind = 0, missing = 0, match = 0, speculative = 0, spec_match = 0;
	uint64_t diff_addr = 0, diff_ud = 0, diff_cs = 0, diff_stages = 0, diff_packet = 0;
	uint64_t ahead_sum = 0, ahead_min = UINT64_MAX;
	uint64_t check_ns = 0;
};

struct Runtime {
	AheadFeed                   feed;
	// feed mode: a pacer hands each op to the sink once the command thread is within `window`
	// ops of it (resolutions made too far ahead are evicted before they are used).
	Sink                        sink;
	uint64_t                    window = 512;
	std::atomic<bool>           pacer_stop {false};
	std::thread                 pacer;
	std::unique_ptr<ParseAhead> parse;
	ExecStats                   exec;   // command thread only
	ExecStats                   last;   // at the previous report
	ParseAhead::Stats           last_parse;
	std::chrono::steady_clock::time_point next_report {};
	std::chrono::steady_clock::time_point started {};
};

Runtime* g_runtime = nullptr;

void Pace(Runtime& rt) {
#if defined(__linux__)
	pthread_setname_np(pthread_self(), "kyty_ahead_pacer");
#endif
	std::array<uint64_t, AheadFeed::QueueCount> fed {};
	std::vector<AheadOp>                       ops(256);
	while (!rt.pacer_stop.load(std::memory_order_relaxed)) {
		bool any = false;
		for (uint32_t queue = 0; queue < AheadFeed::QueueCount; queue++) {
			const uint64_t produced = rt.feed.ProducedSeq(queue);
			if (produced <= fed[queue]) continue;
			const uint64_t retired = rt.feed.RetiredSeq(queue);
			const uint64_t from    = std::max(fed[queue], retired);
			const uint64_t limit   = retired + rt.window;
			if (from >= limit) continue;
			const size_t want = static_cast<size_t>(std::min<uint64_t>(limit - from, ops.size()));
			const size_t n    = rt.feed.Read(queue, from, std::span(ops).first(want));
			for (size_t i = 0; i < n; i++) {
				rt.sink(ops[i], ops[i].feed);
				fed[queue] = ops[i].seq;
				ops[i].regs.reset();
			}
			if (n == 0) fed[queue] = std::max(fed[queue], retired);
			any = any || n != 0;
		}
		if (!any) std::this_thread::sleep_for(std::chrono::microseconds(200));
	}
}

void Report(Runtime& rt) {
	const auto  now = std::chrono::steady_clock::now();
	const auto& e   = rt.exec;
	const auto& l   = rt.last;
	const auto  ps  = rt.parse->GetStats();
	const auto  fs  = rt.feed.GetStats();
	const auto  d   = [](uint64_t a, uint64_t b) { return a - b; };
	const auto  found = d(e.found, l.found);
	std::printf(
	    "ParseAhead t=%lld ops=%llu found=%llu behind=%llu missing=%llu match=%llu spec=%llu "
	    "spec_match=%llu diff_addr=%llu diff_ud=%llu diff_cs=%llu diff_stages=%llu diff_packet=%llu "
	    "ahead_avg=%llu ahead_min=%llu check_us=%llu parse_busy_ms=%llu parse_subs=%llu parse_ops=%llu "
	    "parse_kdw=%llu stop_rewind=%llu stop_unreadable=%llu stop_malformed=%llu stop_depth=%llu "
	    "stop_error=%llu feed_dropped=%llu feed_max_depth=%llu rewind_waits=%llu rewind_wait_ms=%llu\n",
	    static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(now - rt.started).count()),
	    (unsigned long long)d(e.ops, l.ops), (unsigned long long)found,
	    (unsigned long long)d(e.behind, l.behind), (unsigned long long)d(e.missing, l.missing),
	    (unsigned long long)d(e.match, l.match), (unsigned long long)d(e.speculative, l.speculative),
	    (unsigned long long)d(e.spec_match, l.spec_match), (unsigned long long)d(e.diff_addr, l.diff_addr),
	    (unsigned long long)d(e.diff_ud, l.diff_ud), (unsigned long long)d(e.diff_cs, l.diff_cs),
	    (unsigned long long)d(e.diff_stages, l.diff_stages),
	    (unsigned long long)d(e.diff_packet, l.diff_packet),
	    (unsigned long long)(found != 0 ? d(e.ahead_sum, l.ahead_sum) / found : 0),
	    (unsigned long long)(e.ahead_min == UINT64_MAX ? 0 : e.ahead_min),
	    (unsigned long long)(d(e.check_ns, l.check_ns) / 1000u),
	    (unsigned long long)(d(ps.busy_ns, rt.last_parse.busy_ns) / 1000000u),
	    (unsigned long long)d(ps.submissions, rt.last_parse.submissions),
	    (unsigned long long)d(ps.ops, rt.last_parse.ops),
	    (unsigned long long)(d(ps.dwords, rt.last_parse.dwords) / 1000u),
	    (unsigned long long)d(ps.stops[1], rt.last_parse.stops[1]),
	    (unsigned long long)d(ps.stops[2], rt.last_parse.stops[2]),
	    (unsigned long long)d(ps.stops[3], rt.last_parse.stops[3]),
	    (unsigned long long)d(ps.stops[4], rt.last_parse.stops[4]),
	    (unsigned long long)d(ps.stops[5], rt.last_parse.stops[5]), (unsigned long long)fs.dropped,
	    (unsigned long long)fs.max_depth,
	    (unsigned long long)d(ps.rewind_waits, rt.last_parse.rewind_waits),
	    (unsigned long long)(d(ps.rewind_wait_ns, rt.last_parse.rewind_wait_ns) / 1000000u));
	std::fflush(stdout);
	rt.last          = rt.exec;
	rt.exec.ahead_min = UINT64_MAX;
	rt.last.ahead_min = UINT64_MAX;
	rt.last_parse    = ps;
}

} // namespace

Mode GetMode() {
	static const Mode mode = EnvMode();
	return mode;
}

void Start(RenderContext& renderer, Sink sink) {
	if (!Active() || g_runtime != nullptr) return;
	auto* rt    = new Runtime;
	rt->started = std::chrono::steady_clock::now();
	rt->next_report = rt->started + std::chrono::seconds(5);
	ParseAheadHooks hooks;
	hooks.read = [](uint64_t address, void* data, uint64_t size) {
		return LibKernel::Memory::CopySparseMemory(address, data, size);
	};
	hooks.make_state = [&renderer](uint32_t queue) -> std::unique_ptr<AheadState> {
		return std::make_unique<ParseAheadShadow>(renderer, queue);
	};
	rt->parse = std::make_unique<ParseAhead>(rt->feed, std::move(hooks));
	if (GetMode() == Mode::Feed) {
		// KYTY_PARSE_AHEAD_WINDOW (default 512): how far ahead of the command thread ops are fed.
		const char* window = std::getenv("KYTY_PARSE_AHEAD_WINDOW");
		rt->window         = window != nullptr ? std::strtoull(window, nullptr, 10) : 512;
		rt->sink           = std::move(sink);
		rt->pacer          = std::thread([rt] { Pace(*rt); });
	}
	// KYTY_PARSE_AHEAD_REWIND_MS (default 200): wait at unreleased rewinds (0: stop the submission).
	const char* rewind = std::getenv("KYTY_PARSE_AHEAD_REWIND_MS");
	rt->parse->SetRewindWait(std::chrono::milliseconds(rewind != nullptr ? std::atoi(rewind) : 200));
	g_runtime = rt;
	std::printf("ParseAhead: decoding submissions ahead of the command thread (mode %d)\n",
	            static_cast<int>(GetMode()));
}

void Stop() {
	if (g_runtime == nullptr) return;
	g_runtime->pacer_stop = true;
	if (g_runtime->pacer.joinable()) g_runtime->pacer.join();
	g_runtime->parse.reset();
	// The runtime itself stays: the command thread may still look at the feed.
}

bool FeedFlag() {
	if (GetMode() != Mode::Feed) return false;
	return Common::RuntimeToggles::Find("parse_feed") != 0;
}

void OnSubmit(uint32_t queue, uint64_t submission_id, std::span<const uint32_t> commands, bool feed) {
	if (g_runtime == nullptr || g_runtime->parse == nullptr) return;
	g_runtime->parse->Submit(queue, submission_id, commands, feed);
}

void OnSuspendPoint() {
	if (g_runtime == nullptr || g_runtime->parse == nullptr) return;
	g_runtime->parse->ResetQueue(0);
}

void OnExecOp(uint32_t queue, uint64_t submission_id, uint32_t ordinal, const uint32_t* packet,
              uint32_t dwords, const HW::Context& ctx, const HW::Shader& sh) {
	auto* rt = g_runtime;
	if (rt == nullptr) return;
	const auto start  = std::chrono::steady_clock::now();
	auto&      e      = rt->exec;
	const auto lookup = rt->feed.Take(queue, submission_id, ordinal);
	e.ops++;
	if (!lookup.found) {
		(lookup.behind ? e.behind : e.missing)++;
	} else {
		e.found++;
		e.ahead_sum += lookup.ahead;
		e.ahead_min = std::min(e.ahead_min, lookup.ahead);
		if (lookup.op.speculative) e.speculative++;
		if (GetMode() != Mode::On) {
			const uint32_t diff = AheadCompare(lookup.op, ctx, sh, AheadPacketHash(packet, dwords));
			if (diff == AheadDiffNone) {
				e.match++;
				if (lookup.op.speculative) e.spec_match++;
			}
			if ((diff & AheadDiffShaderAddr) != 0) e.diff_addr++;
			if ((diff & AheadDiffUserData) != 0) e.diff_ud++;
			if ((diff & AheadDiffCsRegs) != 0) e.diff_cs++;
			if ((diff & AheadDiffStages) != 0) e.diff_stages++;
			if ((diff & AheadDiffPacket) != 0) e.diff_packet++;
		}
	}
	const auto end = std::chrono::steady_clock::now();
	e.check_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
	if (end >= rt->next_report) {
		rt->next_report = end + std::chrono::seconds(5);
		Report(*rt);
	}
}

AheadFeed* Feed() {
	return g_runtime != nullptr ? &g_runtime->feed : nullptr;
}

} // namespace ParseAheadRuntime

} // namespace Libs::Graphics
