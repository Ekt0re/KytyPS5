#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_HELDRANGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_HELDRANGE_H_

#include "loader/systemContent.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

// GTA VI only (PPSA38500, version 01.002.001): one guest range, the game's pool of DCB command
// chunks, whose pages the memory tracker does not write-watch. GTA VI records its DCB commands
// upward from the start of a chunk and copies each draw's constant blocks downward from its end
// (eboot 0x74a50 and the other draw back ends), so watching those pages makes every later CPU
// write into a chunk fault, and, inside the zero-copy buffer the buffer cache builds over the
// game's device heap, wait for the GPU.
//
// Held pages stay CPU-dirty: a buffer that covers them uploads them again on every pass, as the
// storm rule's held pages do. The buffer cache copies read-only ranges inside the pool into the
// stream buffer when a draw binds them, and fences each chunk against early recycling
// (BufferCache::ObtainBuffer, ChunkFences). The game never changes a constant block after the draw
// that uses it is recorded, so that copy is exact.
//
// On by default for that title and version only: the pool is found through the game's own
// globals at fixed eboot addresses (chunkStats.h). KYTY_CHUNK_SNAPSHOT=0 turns it off.
#include "common/runtimeToggles.h"

namespace Libs::Graphics::HeldRange {

inline std::atomic<uint64_t> g_begin {0};
inline std::atomic<uint64_t> g_end {0};

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_CHUNK_SNAPSHOT");
		if (value != nullptr && value[0] == '0') {
			return false;
		}
		std::string title_id;
		std::string app_ver;
		return Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) &&
		       title_id == "PPSA38500" &&
		       Loader::SystemContentParamSfoGetString("APP_VER", &app_ver) &&
		       app_ver == "01.002.001";
	}();
	return enabled;
}

// [begin, end) of the held range, or begin == end when there is none.
[[nodiscard]] inline std::pair<uint64_t, uint64_t> Get() {
	const auto begin = g_begin.load(std::memory_order_acquire);
	if (begin == 0) {
		return {0, 0};
	}
	return {begin, g_end.load(std::memory_order_relaxed)};
}

[[nodiscard]] inline bool Contains(uint64_t address, uint64_t size) {
	const auto [begin, end] = Get();
	return begin != end && address >= begin && address + size <= end;
}

inline void Set(uint64_t begin, uint64_t end) {
	g_end.store(end, std::memory_order_relaxed);
	g_begin.store(begin, std::memory_order_release);
}

// POOL_GPU_CLEAN (GTA VI only, KYTY_GAME_PATCH_POOL_GPU_CLEAN=1, runtime toggle pool_gpu_clean):
// a GPU-written binding that covers the held pool does not make its pages GPU-dirty. The game
// builds no command buffer on the GPU and copies constant blocks into its chunks on the CPU (engine
// notes 9.7.9), so the GPU writes nothing there; but InstanceCulling and other programs bind ranges
// of the device heap that cover the pool, and marking those pages GPU-written made every later CPU
// write of commands (the Agc packet writers at chunk+0x80) and every PM4 read of the chunk wait
// for a copy-back. Held pages then stay CPU-dirty (uploaded on use) instead.
[[nodiscard]] inline bool KeepPoolCpuOwned() {
	static const bool requested = [] {
		const char* value = std::getenv("KYTY_GAME_PATCH_POOL_GPU_CLEAN");
		return value != nullptr && value[0] == '1';
	}();
	if (!requested || !Enabled()) {
		return false;
	}
	// The toggle file is re-read at most every 512th call (its Find takes a mutex).
	static std::atomic<uint32_t> calls {0};
	static std::atomic<bool>     on {true};
	if (Common::RuntimeToggles::Enabled() && (calls.fetch_add(1, std::memory_order_relaxed) & 511u) == 0) {
		on.store(Common::RuntimeToggles::Find("pool_gpu_clean") != 0, std::memory_order_relaxed);
	}
	return on.load(std::memory_order_relaxed);
}

} // namespace Libs::Graphics::HeldRange

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_HELDRANGE_H_
