#ifndef KYTY_COMMON_CPU_REPLAY_H_
#define KYTY_COMMON_CPU_REPLAY_H_

#include <atomic>
#include <chrono>
#include <cstdint>

// CPU-only frame replay (KYTY_REPLAY_CPU_ONLY=1, see docs/frame-capture.md): the GPU command
// thread parses, walks, looks up, builds descriptors and records command buffers as usual, but
// no recorded work reaches the GPU.
namespace Common::NullGpu {

namespace Detail {
inline std::atomic<bool> g_on {false};
} // namespace Detail

// Queue submissions keep their semaphores and fences but carry no command buffers (the GPU runs
// nothing), occlusion results read as zero, and GPU-to-guest write-backs (readbacks) are dropped:
// guest memory keeps what the capture recorded.
[[nodiscard]] inline bool Enabled() noexcept {
	return Detail::g_on.load(std::memory_order_relaxed);
}

inline void Enable() noexcept {
	Detail::g_on.store(true, std::memory_order_release);
}

} // namespace Common::NullGpu

// Exclusive wall time of the GPU command thread per phase of its work. Off by default
// (KYTY_CPU_PHASES=1, on by default in a CPU-only replay); only the thread that called
// RegisterThread is measured, and only inside a phase (its idle waits are not counted). Nested
// scopes charge their time to the innermost phase.
namespace Common::CpuPhases {

enum class Phase : uint8_t {
	None, // Not measured (idle, or not inside any phase).
	Other,       // PM4 parse, register state, draw and dispatch set-up, command recording.
	Walk,        // Resource walks (SRT materialization).
	Program,     // Shader program lookups (without their walks).
	Pipeline,    // Pipeline lookups (and creations).
	Texture,     // Texture cache lookups.
	Buffer,      // Buffer cache lookups.
	Heap,        // Image heap discovery.
	Descriptors, // Descriptor building and binding.
	Barriers,    // Barrier computation and recording.
	Readback,    // Synchronous readbacks (without their waits).
	Submit,      // Queue submissions.
	Wait,        // Waits for the GPU (ticks, fences).
	ReplayMemory, // The replay writing recorded guest memory (replay overhead, not game work).
	Count
};

constexpr int PhaseCount = static_cast<int>(Phase::Count);

[[nodiscard]] inline const char* Name(Phase phase) noexcept {
	switch (phase) {
		case Phase::None: return "none";
		case Phase::Other: return "other";
		case Phase::Walk: return "walk";
		case Phase::Program: return "program";
		case Phase::Pipeline: return "pipeline";
		case Phase::Texture: return "texture";
		case Phase::Buffer: return "buffer";
		case Phase::Heap: return "heap";
		case Phase::Descriptors: return "descriptors";
		case Phase::Barriers: return "barriers";
		case Phase::Readback: return "readback";
		case Phase::Submit: return "submit";
		case Phase::Wait: return "wait";
		case Phase::ReplayMemory: return "replay_memory";
		case Phase::Count: break;
	}
	return "?";
}

namespace Detail {
inline std::atomic<bool>     g_enabled {false};
inline std::atomic<uint64_t> g_ns[PhaseCount] {};
inline std::atomic<uint64_t> g_calls[PhaseCount] {};

struct ThreadState {
	bool     measured = false;
	Phase    current  = Phase::None;
	uint64_t last     = 0;
};
inline thread_local ThreadState t_state;

inline uint64_t Now() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

inline void Switch(Phase next) noexcept {
	auto&      state = t_state;
	const auto now   = Now();
	if (state.current != Phase::None) {
		g_ns[static_cast<int>(state.current)].fetch_add(now - state.last, std::memory_order_relaxed);
	}
	state.current = next;
	state.last    = now;
}
} // namespace Detail

[[nodiscard]] inline bool Enabled() noexcept {
	return Detail::g_enabled.load(std::memory_order_relaxed);
}

inline void Enable(bool on) noexcept {
	Detail::g_enabled.store(on, std::memory_order_release);
}

// The calling thread's phases are measured from now on.
inline void RegisterThread() noexcept {
	Detail::t_state.measured = true;
}

class Scope {
public:
	explicit Scope(Phase phase) noexcept
	    : m_on(Detail::t_state.measured && Detail::g_enabled.load(std::memory_order_relaxed)) {
		if (m_on) {
			m_previous = Detail::t_state.current;
			Detail::Switch(phase);
			Detail::g_calls[static_cast<int>(phase)].fetch_add(1, std::memory_order_relaxed);
		}
	}
	~Scope() {
		if (m_on) {
			Detail::Switch(m_previous);
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	bool  m_on;
	Phase m_previous = Phase::None;
};

struct Totals {
	uint64_t ns[PhaseCount] {};
	uint64_t calls[PhaseCount] {};
};

// From any thread; the phase the measured thread is in right now is counted up to its last switch.
[[nodiscard]] inline Totals Read() noexcept {
	Totals totals;
	for (int i = 0; i < PhaseCount; i++) {
		totals.ns[i]    = Detail::g_ns[i].load(std::memory_order_relaxed);
		totals.calls[i] = Detail::g_calls[i].load(std::memory_order_relaxed);
	}
	return totals;
}

} // namespace Common::CpuPhases

#endif /* KYTY_COMMON_CPU_REPLAY_H_ */
