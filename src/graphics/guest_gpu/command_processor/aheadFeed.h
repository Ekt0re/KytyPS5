#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_AHEAD_FEED_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_AHEAD_FEED_H

#include "graphics/guest_gpu/hardwareContext.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace Libs::Graphics {

// KYTY_PARSE_AHEAD (experiment PARX): the register state one upcoming draw or dispatch will see,
// as a parse thread that runs ahead of the command thread decodes it. Shared between every op
// decoded while no register packet changed it (copy on write).
struct AheadRegs {
	HW::Context    ctx;
	HW::UserConfig ucfg;
	HW::Shader     sh;
	uint64_t       index_base_addr              = 0;
	uint32_t       index_type_and_size          = 0;
	uint32_t       index_buffer_size            = 0;
	uint32_t       num_instances                = 1;
	uint64_t       draw_indirect_args_base      = 0;
	uint64_t       dispatch_indirect_args_base  = 0;
};

enum class AheadOpKind : uint8_t { Draw, DrawIndirect, Dispatch, DispatchIndirect };

// Why a parse stopped following a submission before its end.
enum class AheadStop : uint8_t { None, Rewind, Unreadable, Malformed, Depth, Error, Count };

struct AheadOp {
	uint64_t    seq           = 0; // per queue, from 1, gapless
	uint64_t    submission_id = 0; // GuestGpu submission (Pm4Execution::ahead_id)
	uint32_t    ordinal       = 0; // index among the submission's draw/dispatch packets
	uint32_t    queue         = 0;
	AheadOpKind kind          = AheadOpKind::Draw;
	uint8_t     opcode        = 0;
	// The op lies behind a branch or COND_EXEC the parse decided from memory as it was then.
	bool        speculative   = false;
	// KYTY_PARSE_AHEAD=feed: this op's submission is fed to translate-ahead/lookahead from the feed.
	bool        feed          = false;
	uint32_t    dispatch_initiator    = 0;
	std::array<uint32_t, 3> groups {}; // DISPATCH_DIRECT
	uint64_t    indirect_args = 0;     // DISPATCH_INDIRECT / DRAW_*INDIRECT* (0: unknown)
	uint64_t    packet_hash   = 0;     // over the packet's dwords
	std::shared_ptr<const AheadRegs> regs;

	[[nodiscard]] bool IsDispatch() const {
		return kind == AheadOpKind::Dispatch || kind == AheadOpKind::DispatchIndirect;
	}
};

// Hash of a packet's dwords (header included), the same on both sides.
uint64_t AheadPacketHash(const uint32_t* packet, uint32_t dwords);

// Program inputs (shader addresses, user data, thread counts) that differ between what the parse
// saw and the registers the command thread holds at the same op. 0: equal.
enum AheadDiff : uint32_t {
	AheadDiffNone        = 0,
	AheadDiffShaderAddr  = 1u << 0u,
	AheadDiffUserData    = 1u << 1u,
	AheadDiffCsRegs      = 1u << 2u,
	AheadDiffStages      = 1u << 3u,
	AheadDiffIndex       = 1u << 4u,
	AheadDiffPacket      = 1u << 5u,
};
uint32_t AheadCompare(const AheadOp& op, const HW::Context& ctx, const HW::Shader& sh,
                      uint64_t packet_hash);

// The feed: per guest queue, the decoded ops the command thread has not passed yet, oldest
// first. One producer (the parse thread); any number of readers (the command thread checks and
// retires, resolve helpers read ahead). Bounded: the producer waits while a queue holds Capacity
// ops (the command thread retires them as it passes them).
class AheadFeed {
public:
	static constexpr uint32_t QueueCount = 64;
	static constexpr size_t   DefaultCapacity = 32768;

	explicit AheadFeed(size_t capacity = DefaultCapacity): m_capacity(capacity) {}

	// Producer. Sets op.seq. Waits for space up to `wait`; false (op dropped) when there was none.
	bool Push(AheadOp&& op, std::chrono::milliseconds wait = std::chrono::milliseconds(50));
	// Producer: everything queued so far for `queue` is stale (the parse lost track): drop it.
	void Clear(uint32_t queue);

	// Readers: copies of up to out.size() ops of `queue` with seq > after_seq, oldest first.
	size_t Read(uint32_t queue, uint64_t after_seq, std::span<AheadOp> out) const;
	// Readers: waits until `queue` has an op with seq > after_seq (true) or the timeout passed.
	bool WaitNewer(uint32_t queue, uint64_t after_seq, std::chrono::milliseconds timeout) const;
	[[nodiscard]] uint64_t ProducedSeq(uint32_t queue) const;
	[[nodiscard]] uint64_t RetiredSeq(uint32_t queue) const;

	// Command thread: the op for (submission, ordinal), if decoded, and retires every op before
	// it. `found` is false when the parse did not (or not yet) reach it; `ahead` is how many ops
	// the feed held beyond it.
	struct Lookup {
		bool     found = false;
		bool     behind = false; // the parse had not reached this submission/ordinal yet
		AheadOp  op;
		uint64_t ahead = 0;
	};
	Lookup Take(uint32_t queue, uint64_t submission_id, uint32_t ordinal);

	struct Stats {
		uint64_t pushed = 0, dropped = 0, cleared = 0, retired = 0, max_depth = 0;
	};
	[[nodiscard]] Stats GetStats() const;

	void Stop();

private:
	struct Queue {
		std::deque<AheadOp> ops;
		uint64_t            next_seq    = 1;
		uint64_t            retired_seq = 0;
		// Newest (submission, ordinal) pushed, to tell "not yet" from "skipped".
		uint64_t            last_submission = 0;
		uint32_t            last_ordinal    = 0;
	};
	const size_t                    m_capacity;
	mutable std::mutex              m_mutex;
	mutable std::condition_variable m_space;
	mutable std::condition_variable m_newer;
	std::array<Queue, QueueCount>   m_queues;
	bool                            m_stopped = false;
	Stats                           m_stats;
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_AHEAD_FEED_H
