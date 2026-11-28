// KYTY_PARSE_AHEAD (experiment PARX): the parse-ahead walker and the feed on synthetic PM4 streams.
#include "graphics/guest_gpu/command_processor/aheadFeed.h"
#include "graphics/guest_gpu/command_processor/parseAhead.h"
#include "graphics/guest_gpu/pm4.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <map>
#include <memory>
#include <thread>
#include <vector>

using namespace Libs::Graphics;

namespace {

// Guest memory: host buffers registered by address.
class Memory {
public:
	const uint32_t* Add(std::vector<uint32_t> data) {
		m_buffers.push_back(std::make_unique<std::vector<uint32_t>>(std::move(data)));
		return m_buffers.back()->data();
	}
	bool Read(uint64_t address, void* out, uint64_t size) const {
		for (const auto& buffer: m_buffers) {
			const auto base = reinterpret_cast<uint64_t>(buffer->data());
			const auto end  = base + buffer->size() * 4u;
			if (address >= base && address + size <= end) {
				// Word-wise atomic loads: a test's "guest" thread writes concurrently.
				auto* src = reinterpret_cast<uint32_t*>(address);
				auto* dst = static_cast<uint32_t*>(out);
				if (address % 4u != 0 || size % 4u != 0) {
					std::memcpy(out, src, size);
					return true;
				}
				for (uint64_t i = 0; i < size / 4u; i++) {
					dst[i] = std::atomic_ref<uint32_t>(src[i]).load(std::memory_order_acquire);
				}
				return true;
			}
		}
		return false;
	}

private:
	std::vector<std::unique_ptr<std::vector<uint32_t>>> m_buffers;
};

// Compute and pixel user data and the compute program address; counts its packets.
class FakeState final: public AheadState {
public:
	void Reset() override {
		m_regs  = AheadRegs {};
		m_dirty = true;
		resets++;
	}
	bool Apply(uint32_t header, std::span<const uint32_t> body) override {
		applied++;
		const uint32_t opcode = (header >> 8u) & 0xffu;
		if (opcode == 0x7e) return false; // test: a packet the state cannot apply
		if (opcode != Pm4::IT_SET_SH_REG || body.empty()) return true;
		for (size_t i = 1; i < body.size(); i++) {
			const uint32_t reg = body[0] + static_cast<uint32_t>(i - 1);
			if (reg >= Pm4::COMPUTE_USER_DATA_0 && reg < Pm4::COMPUTE_USER_DATA_0 + 16) {
				m_regs.sh.SetCsUserSgpr(reg - Pm4::COMPUTE_USER_DATA_0, body[i]);
			} else if (reg >= Pm4::SPI_SHADER_USER_DATA_PS_0 && reg < Pm4::SPI_SHADER_USER_DATA_PS_0 + 32) {
				m_regs.sh.SetPsUserSgpr(reg - Pm4::SPI_SHADER_USER_DATA_PS_0, body[i]);
			} else if (reg == Pm4::COMPUTE_PGM_LO) {
				HW::CsStageRegisters cs = m_regs.sh.GetCs().cs_regs;
				cs.data_addr            = uint64_t {body[i]} << 8u;
				m_regs.sh.SetCsShader(cs);
			}
		}
		m_dirty = true;
		return true;
	}
	std::shared_ptr<const AheadRegs> Snapshot() override {
		if (m_dirty || m_snapshot == nullptr) {
			m_snapshot = std::make_shared<AheadRegs>(m_regs);
			m_dirty    = false;
		}
		return m_snapshot;
	}
	int resets  = 0;
	int applied = 0;

private:
	AheadRegs                        m_regs;
	std::shared_ptr<const AheadRegs> m_snapshot;
	bool                             m_dirty = true;
};

// Packet builders.
void SetCsUserData(std::vector<uint32_t>& s, uint32_t slot, uint32_t value) {
	s.insert(s.end(), {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + slot, value});
}
void SetCsProgram(std::vector<uint32_t>& s, uint32_t lo) {
	s.insert(s.end(), {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, lo});
}
void Dispatch(std::vector<uint32_t>& s, uint32_t x, uint32_t y = 1, uint32_t z = 1) {
	s.insert(s.end(), {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), x, y, z, 1u});
}
void Draw(std::vector<uint32_t>& s) {
	s.insert(s.end(), {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3u, 2u});
}
void Nop(std::vector<uint32_t>& s, uint32_t dwords) {
	s.push_back(KYTY_PM4(dwords + 1, Pm4::IT_NOP, 0));
	for (uint32_t i = 0; i < dwords; i++) s.push_back(0xdead0000u + i);
}
void Call(std::vector<uint32_t>& s, const uint32_t* target, uint32_t dwords, bool chain = false) {
	const auto address = reinterpret_cast<uint64_t>(target);
	s.insert(s.end(), {KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(address),
	                   static_cast<uint32_t>(address >> 32u), dwords | (chain ? (1u << 20u) : 0u)});
}
// mode 2 (then/else), function 3 (equal).
void Branch(std::vector<uint32_t>& s, const uint64_t* compare, uint64_t reference, const uint32_t* then_buffer,
            uint32_t then_dwords, const uint32_t* else_buffer, uint32_t else_dwords) {
	const auto c = reinterpret_cast<uint64_t>(compare);
	const auto t = reinterpret_cast<uint64_t>(then_buffer);
	const auto e = reinterpret_cast<uint64_t>(else_buffer);
	s.insert(s.end(), {KYTY_PM4(14, Pm4::IT_INDIRECT_BUFFER, 0), 2u | (3u << 8u), static_cast<uint32_t>(c),
	                   static_cast<uint32_t>(c >> 32u), 0xffffffffu, 0xffffffffu,
	                   static_cast<uint32_t>(reference), static_cast<uint32_t>(reference >> 32u),
	                   static_cast<uint32_t>(t), static_cast<uint32_t>(t >> 32u), then_dwords,
	                   static_cast<uint32_t>(e), static_cast<uint32_t>(e >> 32u), else_dwords});
}

struct Fixture {
	Memory                    memory;
	AheadFeed                 feed;
	std::vector<FakeState*>   states;
	std::unique_ptr<ParseAhead> parse;
	std::vector<AheadOp>      sunk;

	explicit Fixture(bool thread = false, size_t capacity = 1u << 16u): feed(capacity) {
		ParseAheadHooks hooks;
		hooks.read       = [this](uint64_t a, void* d, uint64_t n) { return memory.Read(a, d, n); };
		hooks.make_state = [this](uint32_t) {
			auto state = std::make_unique<FakeState>();
			states.push_back(state.get());
			return state;
		};
		hooks.on_op = [this](const AheadOp& op, bool) { sunk.push_back(op); };
		parse       = std::make_unique<ParseAhead>(feed, std::move(hooks), thread);
	}
	std::span<const uint32_t> Buffer(std::vector<uint32_t> data) {
		const auto size = data.size();
		return {memory.Add(std::move(data)), size};
	}
	std::vector<AheadOp> All(uint32_t queue) {
		std::vector<AheadOp> out(1u << 16u);
		out.resize(feed.Read(queue, 0, out));
		return out;
	}
};

} // namespace

TEST(ParseAhead, OrdinalsAndRegisterSnapshots) {
	Fixture              f;
	std::vector<uint32_t> s;
	SetCsProgram(s, 0x1000);
	SetCsUserData(s, 0, 11);
	Dispatch(s, 4);
	Dispatch(s, 5); // no register change: same snapshot
	SetCsUserData(s, 0, 22);
	SetCsUserData(s, 1, 33);
	Nop(s, 3);
	Dispatch(s, 6);
	f.parse->Submit(1, 7, f.Buffer(s));
	f.parse->Drain();
	const auto ops = f.All(1);
	ASSERT_EQ(ops.size(), 3u);
	for (uint32_t i = 0; i < 3; i++) {
		EXPECT_EQ(ops[i].ordinal, i);
		EXPECT_EQ(ops[i].seq, i + 1u);
		EXPECT_EQ(ops[i].submission_id, 7u);
		EXPECT_EQ(ops[i].kind, AheadOpKind::Dispatch);
		EXPECT_FALSE(ops[i].speculative);
	}
	EXPECT_EQ(ops[0].groups[0], 4u);
	EXPECT_EQ(ops[2].groups[0], 6u);
	EXPECT_EQ(ops[0].regs->sh.GetCs().cs_regs.data_addr, 0x100000u);
	EXPECT_EQ(ops[0].regs->sh.GetCs().cs_user_sgpr.value[0], 11u);
	EXPECT_EQ(ops[0].regs.get(), ops[1].regs.get());
	EXPECT_NE(ops[1].regs.get(), ops[2].regs.get());
	EXPECT_EQ(ops[2].regs->sh.GetCs().cs_user_sgpr.value[0], 22u);
	EXPECT_EQ(ops[2].regs->sh.GetCs().cs_user_sgpr.value[1], 33u);
	// The earlier snapshot is unchanged by later packets (copy on write).
	EXPECT_EQ(ops[0].regs->sh.GetCs().cs_user_sgpr.value[1], 0u);
	EXPECT_EQ(f.sunk.size(), 3u);
}

TEST(ParseAhead, StateCarriesAcrossSubmissionsAndResets) {
	Fixture              f;
	std::vector<uint32_t> a;
	SetCsUserData(a, 0, 5);
	std::vector<uint32_t> b;
	Dispatch(b, 1);
	f.parse->Submit(0, 1, f.Buffer(a));
	f.parse->Submit(0, 2, f.Buffer(b));
	f.parse->ResetQueue(0);
	f.parse->Submit(0, 3, f.Buffer(b));
	f.parse->Drain();
	const auto ops = f.All(0);
	ASSERT_EQ(ops.size(), 2u);
	EXPECT_EQ(ops[0].submission_id, 2u);
	EXPECT_EQ(ops[0].ordinal, 0u);
	EXPECT_EQ(ops[0].regs->sh.GetCs().cs_user_sgpr.value[0], 5u);
	EXPECT_EQ(ops[1].submission_id, 3u);
	EXPECT_EQ(ops[1].regs->sh.GetCs().cs_user_sgpr.value[0], 0u);
	EXPECT_EQ(f.states[0]->resets, 1);
}

TEST(ParseAhead, CallsReturnAndChainsReplace) {
	Fixture              f;
	std::vector<uint32_t> inner;
	SetCsUserData(inner, 0, 2);
	Dispatch(inner, 2);
	const auto inner_span = f.Buffer(inner);
	std::vector<uint32_t> tail;
	Dispatch(tail, 4);
	const auto tail_span = f.Buffer(tail);
	std::vector<uint32_t> s;
	Dispatch(s, 1);
	Call(s, inner_span.data(), static_cast<uint32_t>(inner_span.size()));
	Dispatch(s, 3);
	Call(s, tail_span.data(), static_cast<uint32_t>(tail_span.size()), true);
	Dispatch(s, 99); // after the chain: never reached
	f.parse->Submit(0, 1, f.Buffer(s));
	f.parse->Drain();
	const auto ops = f.All(0);
	ASSERT_EQ(ops.size(), 4u);
	for (uint32_t i = 0; i < 4; i++) EXPECT_EQ(ops[i].groups[0], i + 1u);
	EXPECT_EQ(ops[2].regs->sh.GetCs().cs_user_sgpr.value[0], 2u); // set inside the call
}

TEST(ParseAhead, BranchesAreDecidedAndMarkedSpeculative) {
	for (const uint64_t value: {uint64_t {7}, uint64_t {8}}) {
		Fixture              f;
		const auto           compare = f.Buffer({static_cast<uint32_t>(value), 0u});
		std::vector<uint32_t> then_s;
		Dispatch(then_s, 10);
		std::vector<uint32_t> else_s;
		Dispatch(else_s, 20);
		const auto then_span = f.Buffer(then_s);
		const auto else_span = f.Buffer(else_s);
		std::vector<uint32_t> s;
		Dispatch(s, 1);
		Branch(s, reinterpret_cast<const uint64_t*>(compare.data()), 7, then_span.data(),
		       static_cast<uint32_t>(then_span.size()), else_span.data(), static_cast<uint32_t>(else_span.size()));
		f.parse->Submit(0, 1, f.Buffer(s));
		f.parse->Drain();
		const auto ops = f.All(0);
		ASSERT_EQ(ops.size(), 2u);
		EXPECT_FALSE(ops[0].speculative);
		EXPECT_TRUE(ops[1].speculative);
		EXPECT_EQ(ops[1].groups[0], value == 7 ? 10u : 20u);
	}
}

TEST(ParseAhead, CondExecSkipsWhenZero) {
	for (const uint32_t value: {0u, 1u}) {
		Fixture              f;
		const auto           flag = f.Buffer({value});
		const auto           address = reinterpret_cast<uint64_t>(flag.data());
		std::vector<uint32_t> s;
		s.insert(s.end(), {KYTY_PM4(5, Pm4::IT_COND_EXEC, 0), static_cast<uint32_t>(address),
		                   static_cast<uint32_t>(address >> 32u), 0u, 5u});
		Dispatch(s, 1); // 5 dwords
		Dispatch(s, 2);
		f.parse->Submit(0, 1, f.Buffer(s));
		f.parse->Drain();
		const auto ops = f.All(0);
		ASSERT_EQ(ops.size(), value == 0 ? 1u : 2u);
		EXPECT_EQ(ops.back().groups[0], 2u);
		EXPECT_TRUE(ops.back().speculative);
	}
}

TEST(ParseAhead, UnreleasedRewindStops) {
	Fixture              f;
	std::vector<uint32_t> s;
	Dispatch(s, 1);
	s.insert(s.end(), {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u});
	Dispatch(s, 2);
	f.parse->Submit(0, 1, f.Buffer(s));
	std::vector<uint32_t> r;
	r.insert(r.end(), {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0x80000000u});
	Dispatch(r, 3);
	f.parse->Submit(0, 2, f.Buffer(r));
	f.parse->Drain();
	const auto ops = f.All(0);
	ASSERT_EQ(ops.size(), 2u);
	EXPECT_EQ(ops[0].groups[0], 1u);
	EXPECT_EQ(ops[1].groups[0], 3u);
	const auto stats = f.parse->GetStats();
	EXPECT_EQ(stats.stops[static_cast<size_t>(AheadStop::Rewind)], 1u);
	EXPECT_EQ(stats.stops[static_cast<size_t>(AheadStop::None)], 1u);
}

// The guest patches what follows a REWIND and then releases it: the parse waits and reads the
// patched packets.
TEST(ParseAhead, RewindWaitsForReleaseAndRereads) {
	Fixture              f(true);
	f.parse->SetRewindWait(std::chrono::milliseconds(2000));
	std::vector<uint32_t> s;
	Dispatch(s, 1);
	s.insert(s.end(), {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u});
	Dispatch(s, 99); // patched to 2 before the release
	const auto span = f.Buffer(s);
	auto*      words = const_cast<uint32_t*>(span.data());
	f.parse->Submit(0, 1, span);
	std::thread guest([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		std::atomic_ref<uint32_t>(words[8]).store(2u);
		std::atomic_ref<uint32_t>(words[6]).store(0x80000000u);
	});
	guest.join();
	f.parse->Drain();
	const auto ops = f.All(0);
	ASSERT_EQ(ops.size(), 2u);
	EXPECT_EQ(ops[1].groups[0], 2u);
	EXPECT_EQ(f.parse->GetStats().rewind_waits, 1u);
}

TEST(ParseAhead, StateErrorsAndUnreadableBuffersStop) {
	Fixture              f;
	std::vector<uint32_t> s;
	Dispatch(s, 1);
	s.insert(s.end(), {KYTY_PM4(2, 0x7e, 0), 0u});
	Dispatch(s, 2);
	f.parse->Submit(0, 1, f.Buffer(s));
	std::vector<uint32_t> bad;
	Call(bad, reinterpret_cast<const uint32_t*>(uint64_t {0x10000}), 16);
	f.parse->Submit(0, 2, f.Buffer(bad));
	f.parse->Drain();
	EXPECT_EQ(f.All(0).size(), 1u);
	const auto stats = f.parse->GetStats();
	EXPECT_EQ(stats.stops[static_cast<size_t>(AheadStop::Error)], 1u);
	EXPECT_EQ(stats.stops[static_cast<size_t>(AheadStop::Unreadable)], 1u);
}

TEST(ParseAhead, DrawsAndQueuesAreSeparate) {
	Fixture              f;
	std::vector<uint32_t> g;
	Draw(g);
	Draw(g);
	std::vector<uint32_t> c;
	Dispatch(c, 1);
	f.parse->Submit(0, 1, f.Buffer(g));
	f.parse->Submit(3, 2, f.Buffer(c));
	f.parse->Submit(0, 3, f.Buffer(g));
	f.parse->Drain();
	const auto gfx = f.All(0);
	const auto cmp = f.All(3);
	ASSERT_EQ(gfx.size(), 4u);
	ASSERT_EQ(cmp.size(), 1u);
	EXPECT_EQ(gfx[2].submission_id, 3u);
	EXPECT_EQ(gfx[2].ordinal, 0u);
	EXPECT_EQ(gfx[3].seq, 4u);
	EXPECT_EQ(gfx[0].kind, AheadOpKind::Draw);
	EXPECT_EQ(cmp[0].seq, 1u);
	EXPECT_EQ(f.states.size(), 2u);
}

TEST(AheadFeed, TakeRetiresFindsAndTellsBehindFromMissing) {
	AheadFeed feed(16);
	const auto push = [&](uint64_t sub, uint32_t ord) {
		AheadOp op;
		op.submission_id = sub;
		op.ordinal       = ord;
		ASSERT_TRUE(feed.Push(std::move(op)));
	};
	push(1, 0);
	push(1, 1);
	push(1, 3); // ordinal 2 was skipped by the parse
	push(2, 0);
	auto r = feed.Take(0, 1, 1);
	EXPECT_TRUE(r.found);
	EXPECT_EQ(r.ahead, 2u);
	EXPECT_EQ(feed.RetiredSeq(0), 2u);
	r = feed.Take(0, 1, 2);
	EXPECT_FALSE(r.found);
	EXPECT_FALSE(r.behind);
	r = feed.Take(0, 2, 0);
	EXPECT_TRUE(r.found);
	r = feed.Take(0, 2, 1);
	EXPECT_FALSE(r.found);
	EXPECT_TRUE(r.behind);
	EXPECT_EQ(feed.GetStats().retired, 4u);
}

TEST(AheadFeed, CompareFindsEachKindOfDifference) {
	AheadRegs regs;
	HW::CsStageRegisters cs;
	cs.data_addr    = 0x1000;
	cs.num_thread_x = 64;
	regs.sh.SetCsShader(cs);
	regs.sh.SetCsUserSgpr(0, 9);
	AheadOp op;
	op.kind        = AheadOpKind::Dispatch;
	op.regs        = std::make_shared<AheadRegs>(regs);
	const uint32_t packet[5] = {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 1};
	op.packet_hash = AheadPacketHash(packet, 5);
	HW::Context ctx;
	HW::Shader  sh = regs.sh;
	EXPECT_EQ(AheadCompare(op, ctx, sh, op.packet_hash), 0u);
	sh.SetCsUserSgpr(0, 10);
	EXPECT_EQ(AheadCompare(op, ctx, sh, op.packet_hash), uint32_t {AheadDiffUserData});
	sh = regs.sh;
	cs.num_thread_x = 32;
	sh.SetCsShader(cs);
	EXPECT_EQ(AheadCompare(op, ctx, sh, op.packet_hash), uint32_t {AheadDiffCsRegs});
	EXPECT_NE(AheadCompare(op, ctx, regs.sh, op.packet_hash + 1) & AheadDiffPacket, 0u);
	op.kind = AheadOpKind::Draw;
	HW::Shader g = regs.sh;
	g.SetPsShaderBase(0x5000);
	EXPECT_EQ(AheadCompare(op, ctx, g, op.packet_hash), uint32_t {AheadDiffShaderAddr});
}

// A producer thread, the command thread taking every op in order, and a reader ahead: nothing
// lost, nothing out of order, the producer held back by the capacity (run under TSan too).
TEST(AheadFeed, ConcurrentProducerConsumerAndReader) {
	constexpr uint32_t Submissions = 2000;
	constexpr uint32_t PerSub      = 50;
	Fixture            f(true, 64);
	std::vector<std::span<const uint32_t>> buffers;
	for (uint32_t i = 0; i < Submissions; i++) {
		std::vector<uint32_t> s;
		for (uint32_t j = 0; j < PerSub; j++) {
			if (j % 7 == 0) SetCsUserData(s, 0, i * 1000 + j);
			Dispatch(s, j + 1);
		}
		buffers.push_back(f.Buffer(s));
	}
	std::atomic<bool> done {false};
	std::atomic<uint64_t> read_ops {0};
	std::thread reader([&] {
		std::vector<AheadOp> window(256);
		uint64_t             after = 0;
		while (!done.load()) {
			const auto n = f.feed.Read(0, after, window);
			for (size_t k = 0; k < n; k++) {
				EXPECT_GT(window[k].seq, after);
				after = window[k].seq;
			}
			read_ops += n;
			if (n == 0) f.feed.WaitNewer(0, after, std::chrono::milliseconds(1));
		}
	});
	std::thread submitter([&] {
		for (uint32_t i = 0; i < Submissions; i++) f.parse->Submit(0, i + 1, buffers[i]);
	});
	uint64_t found = 0, behind_waits = 0;
	for (uint32_t i = 0; i < Submissions; i++) {
		for (uint32_t j = 0; j < PerSub; j++) {
			for (;;) {
				const auto r = f.feed.Take(0, i + 1, j);
				if (r.found) {
					found++;
					EXPECT_EQ(r.op.groups[0], j + 1);
					EXPECT_EQ(r.op.regs->sh.GetCs().cs_user_sgpr.value[0], i * 1000 + (j / 7) * 7);
					break;
				}
				ASSERT_TRUE(r.behind) << i << " " << j;
				behind_waits++;
				std::this_thread::yield();
			}
		}
	}
	submitter.join();
	f.parse->Drain();
	done = true;
	reader.join();
	EXPECT_EQ(found, uint64_t {Submissions} * PerSub);
	EXPECT_EQ(f.feed.GetStats().dropped, 0u);
	EXPECT_GT(read_ops.load(), 0u);
}

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
