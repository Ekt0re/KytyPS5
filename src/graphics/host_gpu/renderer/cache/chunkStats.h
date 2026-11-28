#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_CHUNKSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_CHUNKSTATS_H_

#include "kernel/memory.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

// Diagnostic, KYTY_CHUNK_STATS=1 (GTA VI, PPSA38500 01.002.001 only).
//
// GTA VI's DCB builders record commands upward from the start of a command chunk and copy each
// draw's constant blocks downward from its end, with a V# per block (eboot 0x74a50 and the other
// draw back ends). The chunks are the slots of one pool whose base, slot count and slot size the
// game keeps in its own globals (eboot va 0xE3BED90, 0xE3BEDA0, 0xE3BEDA4; written once by
// 0x851d9f0 at device init). This diagnostic reads that pool range from guest memory and
// splits buffer write faults, zero-copy read waits and zero-copy fences into inside and outside
// it. For read-only ranges inside it, it also counts which condition kept ObtainBuffer's
// per-draw stream copy from taking them. Every 10 s it prints a "[chunks]" line to stdout.
// Nothing here changes behaviour.

namespace Libs::Graphics::ChunkStats {

// Guest addresses of the pool globals (load base 0x900000000 + eboot va).
inline constexpr uint64_t kPoolBaseVa  = 0x900000000ull + 0xE3BED90ull; // qword
inline constexpr uint64_t kPoolCountVa = 0x900000000ull + 0xE3BEDA0ull; // dword
inline constexpr uint64_t kPoolSlotVa  = 0x900000000ull + 0xE3BEDA4ull; // dword

// Why a read-only range inside the pool was not stream-copied (ObtainBuffer's conditions, in the
// order the code tests them).
enum class Skip : uint8_t {
	TooLarge,
	ZeroCopy,
	GpuModified,
	NotCpuDirty,
	Image,
	StreamFull,
	Count
};

struct State {
	std::atomic<uint64_t> base {0};
	std::atomic<uint64_t> end {0};
	std::atomic<uint32_t> count {0};
	std::atomic<uint32_t> slot {0};
	std::atomic<uint64_t> write_faults {0};
	std::atomic<uint64_t> write_faults_pool {0};
	std::atomic<uint64_t> zc_waits {0};
	std::atomic<uint64_t> zc_waits_pool {0};
	std::atomic<uint64_t> zc_wait_us {0};
	std::atomic<uint64_t> zc_wait_pool_us {0};
	std::atomic<uint64_t> zc_fences {0};
	std::atomic<uint64_t> zc_fences_pool {0};
	std::atomic<uint64_t> obtains_pool {0};         // ObtainBuffer calls on ranges in the pool
	std::atomic<uint64_t> obtains_pool_written {0}; // of those, written bindings
	std::atomic<uint64_t> streamed_pool {0};        // read-only, served by the stream copy
	std::array<std::atomic<uint64_t>, static_cast<size_t>(Skip::Count)> skips {};
	// GTA VI chunk snapshot (heldRange.h) fences: marks (a chunk's top page watched for a newer
	// tick), and guest writes that waited for a chunk's tick.
	std::atomic<uint64_t> fence_marks {0};
	std::atomic<uint64_t> fence_waits {0};
	std::atomic<uint64_t> fence_wait_us {0};
	// Bindings that overlap the pool but are not copied per draw (written ones, and read-only ones
	// too large for the copy or crossing the pool's edge), by range; drained by the reporter.
	struct Binding {
		uint64_t vaddr   = 0;
		uint64_t size    = 0;
		bool     written = false;
		uint64_t count   = 0;
	};
	std::mutex                             bindings_mutex;
	std::unordered_map<uint64_t, Binding>  bindings;
};

inline State& Get() {
	static State state;
	return state;
}

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_CHUNK_STATS");
		return value != nullptr && value[0] != '\0' && value[0] != '0';
	}();
	return enabled;
}

// A guest read that cannot fault: through the address space's backing when it owns the range,
// else (the eboot's own data) through ReadProcessMemory, which fails instead of faulting
// (chunkStats.cpp).
bool ReadGuest(uint64_t address, void* data, uint64_t size);

// Reads the pool globals; keeps the range only when they look like the game's pool (true then).
inline bool RefreshPool() {
	uint64_t base  = 0;
	uint32_t count = 0;
	uint32_t slot  = 0;
	if (!ReadGuest(kPoolBaseVa, &base, sizeof(base)) ||
	    !ReadGuest(kPoolCountVa, &count, sizeof(count)) ||
	    !ReadGuest(kPoolSlotVa, &slot, sizeof(slot))) {
		return false;
	}
	const uint64_t size = uint64_t {count} * slot;
	if (base == 0 || count == 0 || count > 4096 || slot < 0x1000 || slot > (64u << 20u) ||
	    size > (uint64_t {4} << 30u)) {
		return false;
	}
	auto& s = Get();
	s.count.store(count, std::memory_order_relaxed);
	s.slot.store(slot, std::memory_order_relaxed);
	s.end.store(base + size, std::memory_order_relaxed);
	s.base.store(base, std::memory_order_relaxed);
	return true;
}

[[nodiscard]] inline bool InPool(uint64_t address, uint64_t size = 1) {
	const auto& s    = Get();
	const auto  base = s.base.load(std::memory_order_relaxed);
	return base != 0 && address < s.end.load(std::memory_order_relaxed) && address + size > base;
}

inline void PrintBindings();

inline void StartReporter() {
	static std::atomic<bool> started {false};
	if (started.exchange(true)) {
		return;
	}
	std::thread([] {
		using namespace std::chrono_literals;
		auto& s = Get();
		std::array<uint64_t, 13 + static_cast<size_t>(Skip::Count)> last {};
		uint64_t last_marks = 0, last_waits = 0, last_wait_us = 0;
		for (;;) {
			std::this_thread::sleep_for(10s);
			RefreshPool();
			const std::array<uint64_t, 13 + static_cast<size_t>(Skip::Count)> now {
			    s.write_faults.load(), s.write_faults_pool.load(), s.zc_waits.load(),
			    s.zc_waits_pool.load(), s.zc_wait_us.load(), s.zc_wait_pool_us.load(),
			    s.zc_fences.load(), s.zc_fences_pool.load(), s.obtains_pool.load(),
			    s.obtains_pool_written.load(), s.streamed_pool.load(), 0, 0,
			    s.skips[0].load(), s.skips[1].load(), s.skips[2].load(), s.skips[3].load(),
			    s.skips[4].load(), s.skips[5].load()};
			std::array<uint64_t, now.size()> d {};
			for (size_t i = 0; i < now.size(); i++) d[i] = now[i] - last[i];
			last = now;
			std::printf("[chunks] pool 0x%011" PRIx64 "+0x%" PRIx64 " (%u x 0x%x) | write faults %" PRIu64
			            " (in pool %" PRIu64 ") | zc waits %" PRIu64 " %.0f ms (in pool %" PRIu64
			            " %.0f ms) | zc fences %" PRIu64 " (pool buffers %" PRIu64
			            ") | pool obtains %" PRIu64 " (written %" PRIu64 "), streamed %" PRIu64
			            ", not streamed: too large %" PRIu64 ", zero-copy %" PRIu64
			            ", gpu-modified %" PRIu64 ", not cpu-dirty %" PRIu64 ", image %" PRIu64
			            ", stream full %" PRIu64 " (per 10 s)\n",
			            s.base.load(), s.end.load() - s.base.load(), s.count.load(), s.slot.load(),
			            d[0], d[1], d[2], static_cast<double>(d[4]) / 1000.0, d[3],
			            static_cast<double>(d[5]) / 1000.0, d[6], d[7], d[8], d[9], d[10], d[13],
			            d[14], d[15], d[16], d[17], d[18]);
			{
				const auto marks = s.fence_marks.load(), waits = s.fence_waits.load(),
				           wait_us = s.fence_wait_us.load();
				std::printf("[chunks] fences: %" PRIu64 " marks, %" PRIu64 " waits %.0f ms (per 10 s)\n",
				            marks - last_marks, waits - last_waits,
				            static_cast<double>(wait_us - last_wait_us) / 1000.0);
				last_marks = marks, last_waits = waits, last_wait_us = wait_us;
			}
			PrintBindings();
			std::fflush(stdout);
		}
	}).detach();
}

inline void NoteBinding(uint64_t vaddr, uint64_t size, bool written) {
	auto&           s = Get();
	std::lock_guard lock(s.bindings_mutex);
	if (s.bindings.size() >= 4096) return;
	const uint64_t key = (vaddr * 0x9E3779B97F4A7C15ull) ^ (size << 1u) ^ (written ? 1u : 0u);
	auto&          b   = s.bindings[key];
	b.vaddr            = vaddr;
	b.size             = size;
	b.written          = written;
	b.count++;
}

inline void PrintBindings() {
	auto&                               s = Get();
	std::vector<State::Binding>         list;
	{
		std::lock_guard lock(s.bindings_mutex);
		for (const auto& [key, b]: s.bindings) list.push_back(b);
		s.bindings.clear();
	}
	if (list.empty()) return;
	std::sort(list.begin(), list.end(),
	          [](const auto& a, const auto& b) { return a.count > b.count; });
	const auto base = s.base.load();
	const auto end  = s.end.load();
	std::printf("[chunks] %zu distinct bindings over the pool not copied per draw; top:\n",
	            list.size());
	for (size_t i = 0; i < list.size() && i < 12; i++) {
		const auto& b     = list[i];
		const auto  lo    = std::max(b.vaddr, base);
		const auto  hi    = std::min(b.vaddr + b.size, end);
		std::printf("[chunks]   %s 0x%011" PRIx64 "+0x%" PRIx64 " x%" PRIu64 " overlap 0x%011" PRIx64
		            "+0x%" PRIx64 "\n",
		            b.written ? "written" : "read   ", b.vaddr, b.size, b.count, lo,
		            hi > lo ? hi - lo : 0);
	}
}

inline void NoteWriteFault(uint64_t address) {
	auto& s = Get();
	s.write_faults.fetch_add(1, std::memory_order_relaxed);
	if (InPool(address)) s.write_faults_pool.fetch_add(1, std::memory_order_relaxed);
}

inline void NoteZeroCopyWait(uint64_t address, uint64_t size, uint64_t us) {
	auto& s = Get();
	s.zc_waits.fetch_add(1, std::memory_order_relaxed);
	s.zc_wait_us.fetch_add(us, std::memory_order_relaxed);
	if (InPool(address, size)) {
		s.zc_waits_pool.fetch_add(1, std::memory_order_relaxed);
		s.zc_wait_pool_us.fetch_add(us, std::memory_order_relaxed);
	}
}

inline void NoteZeroCopyFence(uint64_t buffer_address, uint64_t buffer_size) {
	auto& s = Get();
	s.zc_fences.fetch_add(1, std::memory_order_relaxed);
	if (InPool(buffer_address, buffer_size)) s.zc_fences_pool.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Libs::Graphics::ChunkStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_CHUNKSTATS_H_
