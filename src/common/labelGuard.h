#ifndef KYTY_COMMON_LABEL_GUARD_H_
#define KYTY_COMMON_LABEL_GUARD_H_

#include <atomic>
#include <cstdint>
#include <cstring>

// Title patch LABEL_LOADS (loader/titlePatches.h, GTA VI 01.002.001): the guest's label arrays
// are found through two pointers in the game's globals. The GPU thread reports every GPU write
// (bindings, fills, copies, device-address stores) that overlaps a label byte; after one, label
// loads are no longer served from the backing (the GPU value must win), so the patch only ever
// skips copy-backs of bytes the GPU never wrote.
namespace Common::LabelGuard {

struct Array {
	uint64_t pointer_va; // guest address of the pointer to the array
	uint64_t bytes;
};

inline std::atomic<bool>     g_enabled {false};
inline Array                 g_arrays[2] {};
inline std::atomic<uint64_t> g_gpu_overlaps {0};

[[nodiscard]] inline uint64_t ArrayBase(const Array& array) noexcept {
	uint64_t base = 0;
	std::memcpy(&base, reinterpret_cast<const void*>(array.pointer_va), sizeof(base));
	return base;
}

[[nodiscard]] inline bool Overlaps(uint64_t begin, uint64_t end) noexcept {
	for (const auto& array: g_arrays) {
		const auto base = ArrayBase(array);
		if (base != 0 && begin < base + array.bytes && end > base) {
			return true;
		}
	}
	return false;
}

// GPU thread: a GPU write to [begin, end).
inline void NoteGpuWrite(uint64_t begin, uint64_t end) noexcept {
	if (g_enabled.load(std::memory_order_relaxed) && Overlaps(begin, end)) {
		g_gpu_overlaps.fetch_add(1, std::memory_order_release);
	}
}

} // namespace Common::LabelGuard

#endif /* KYTY_COMMON_LABEL_GUARD_H_ */
