#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKPIGGYBACK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKPIGGYBACK_H_

#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/hotReadbackTable.h"
#include "graphics/host_gpu/renderer/cache/readbackBatch.h"
#include "graphics/host_gpu/renderer/cache/recentGpuWrites.h"

#include <cstdint>
#include <vector>

// The range rules of BufferCache::CollectPiggybackDownloads (KYTY_READBACK_HOT): take bounded hot
// ranges and finished recent writes that no batch window claims, then append their windows. The
// device work is injected so the same rules can be tested on the host. Pure logic, no Vulkan.
namespace Libs::Graphics::ReadbackPiggyback {

struct Ops {
	virtual ~Ops() = default;
	// Estimated copy bytes, zero when the range cannot be copied.
	[[nodiscard]] virtual uint64_t Estimate(uint64_t address, uint64_t size) const = 0;
	// Whether a hot buffer can be copied: known, not a duplicate when avoid_buffer, and eligible.
	[[nodiscard]] virtual bool Accept(uint64_t address, uint64_t size, bool avoid_buffer) const = 0;
	// Performs the copy; returns false when no bytes were collected. The collector owns total_size.
	virtual bool Download(uint64_t address, uint64_t size, bool avoid_buffer,
	                      uint64_t& total_size) = 0;
};

// Calls visit with the parts of [address, address + size) that no claimed range covers.
template <class Visit>
void ForEachUnclaimed(const RangeSet& claimed, uint64_t address, uint64_t size, Visit&& visit) {
	const uint64_t end    = address + size;
	uint64_t       cursor = address;
	claimed.ForEachInRange(address, size, [&](uint64_t begin, uint64_t last) {
		if (begin > cursor) {
			visit(cursor, begin - cursor);
		}
		cursor = last;
	});
	if (cursor < end) {
		visit(cursor, end - cursor);
	}
}

// `get_writer_tick` is read only after the hot pass and only while budget remains: the caller's
// semaphore refresh stays off the hot path. Zero means no GPU tick yet and rejects every recent
// write. `budget` is the byte budget for the extra parts. Returns the number of parts added.
template <class OpsImpl, class GetWriterTick>
size_t Collect(OpsImpl& ops, HotReadbackTable& hots, const RecentGpuWriteRing& writes,
               uint64_t now_tick, GetWriterTick&& get_writer_tick,
               std::vector<ReadbackBatch::Range>& windows, uint64_t& total_size, uint64_t budget) {
	using ReadbackBatch::Range;
	size_t   extra = 0;
	RangeSet claimed;
	// The caller's windows are the batch's starting ranges. Snapshot the claims before any
	// piggybacked window is appended, so the two never alias during collection.
	for (const auto& window: windows) {
		claimed.Add(window.begin, window.Size());
	}
	const auto collect = [&](uint64_t address, uint64_t size, bool avoid_buffer) {
		if (budget == 0) return;
		const auto estimate = ops.Estimate(address, size);
		if (estimate == 0 || estimate > budget) return;
		if (!ops.Accept(address, size, avoid_buffer)) return;
		const auto before = total_size;
		if (ops.Download(address, size, avoid_buffer, total_size)) {
			// A Range holds {begin, end}: the end is the address plus the size, not the size.
			windows.push_back({address, address + size});
			budget -= total_size - before;
			extra++;
		}
	};
	hots.ForEachHot(now_tick, [&](uint64_t address, uint64_t size) {
		collect(address, size, true);
	});
	if (budget == 0) return extra;
	const auto writer_tick = get_writer_tick();
	if (writer_tick == 0) return extra;
	writes.ForEachNewest(writer_tick, [&](uint64_t address, uint64_t size, bool finished) {
		if (finished && budget != 0) {
			ForEachUnclaimed(claimed, address, size, [&](uint64_t piece, uint64_t piece_size) {
				collect(piece, piece_size, false);
			});
		}
		claimed.Add(address, size);
		return budget != 0;
	});
	return extra;
}

} // namespace Libs::Graphics::ReadbackPiggyback

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKPIGGYBACK_H_
