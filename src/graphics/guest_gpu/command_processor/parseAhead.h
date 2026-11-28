#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PARSE_AHEAD_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PARSE_AHEAD_H

#include "graphics/guest_gpu/command_processor/aheadFeed.h"

#include <array>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace Libs::Graphics {

// Draw and dispatch packets: the ops both the parse and the command thread count.
bool ParseAheadIsOp(uint32_t opcode);

// The register state of one guest queue as the parse thread follows it.
class AheadState {
public:
	virtual ~AheadState() = default;
	// The command processor's Reset (a suspend point on the graphics queue).
	virtual void Reset() = 0;
	// Every packet that is not a draw, dispatch or command-buffer control packet. The state
	// applies the register packets among them and ignores the rest. False: the state can no
	// longer be trusted (the parse of this submission stops).
	virtual bool Apply(uint32_t header, std::span<const uint32_t> body) = 0;
	// The state for the next op; the same pointer while nothing changed.
	virtual std::shared_ptr<const AheadRegs> Snapshot() = 0;
};

struct ParseAheadHooks {
	// Reads guest memory without faulting (any thread). False: not readable.
	std::function<bool(uint64_t address, void* data, uint64_t size)> read;
	std::function<std::unique_ptr<AheadState>(uint32_t queue)>         make_state;
	// Optional: called on the parse thread after each op is in the feed, with the job's flag.
	std::function<void(const AheadOp& op, bool feed)>                  on_op;
};

// KYTY_PARSE_AHEAD (experiment PARX): a thread that decodes submitted PM4 streams ahead of the
// command thread, in each queue's order, and puts every draw and dispatch with its register state
// into an AheadFeed. It only reads: packets that depend on GPU-time memory (branches, COND_EXEC)
// are decided from memory as it is when the parse gets there and the ops behind them marked
// speculative; an unreleased REWIND ends the parse of that submission. The command thread does
// not depend on it: it checks (verify) and retires what it finds.
class ParseAhead {
public:
	ParseAhead(AheadFeed& feed, ParseAheadHooks hooks, bool thread = true);
	~ParseAhead();
	ParseAhead(const ParseAhead&)            = delete;
	ParseAhead& operator=(const ParseAhead&) = delete;

	// Any thread, in each queue's submission order.
	void Submit(uint32_t queue, uint64_t submission_id, std::span<const uint32_t> commands,
	            bool feed = false);
	void ResetQueue(uint32_t queue);
	// Waits until every job submitted so far is parsed (or runs them here without a thread).
	void Drain();
	// How long the parse waits at an unreleased REWIND for the guest to release it (0: stop there).
	void SetRewindWait(std::chrono::milliseconds wait) { m_rewind_wait = wait; }

	struct Stats {
		uint64_t submissions = 0, packets = 0, ops = 0, speculative = 0, dwords = 0, busy_ns = 0;
		uint64_t rewind_waits = 0, rewind_wait_ns = 0;
		std::array<uint64_t, static_cast<size_t>(AheadStop::Count)> stops {};
	};
	[[nodiscard]] Stats GetStats() const;

	static constexpr uint32_t MaxDepth  = 8;
	static constexpr uint64_t MaxDwords = uint64_t {1} << 22u; // one submission's copies

private:
	struct Job {
		bool                      reset = false;
		bool                      feed  = false;
		uint32_t                  queue = 0;
		uint64_t                  submission_id = 0;
		std::span<const uint32_t> commands;
	};
	void      Run();
	void      ParseJob(const Job& job);
	AheadStop Walk(const Job& job, AheadState& state);
	AheadState& State(uint32_t queue);
	bool        WaitRewind(uint64_t address);

	AheadFeed&      m_feed;
	ParseAheadHooks m_hooks;
	std::array<std::unique_ptr<AheadState>, AheadFeed::QueueCount> m_states;

	mutable std::mutex      m_mutex;
	std::condition_variable m_work;
	std::condition_variable m_idle;
	std::deque<Job>         m_jobs;
	bool                    m_busy = false;
	bool                    m_stop = false;

	std::atomic<uint64_t> m_submissions {0}, m_packets {0}, m_ops {0}, m_speculative {0},
	    m_dwords {0}, m_busy_ns {0};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(AheadStop::Count)> m_stops {};

	std::chrono::milliseconds m_rewind_wait {0};
	std::atomic<uint64_t>     m_rewind_waits {0}, m_rewind_wait_ns {0};

	std::thread m_thread;
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PARSE_AHEAD_H
