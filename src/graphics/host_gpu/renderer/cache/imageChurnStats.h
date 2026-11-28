#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGECHURNSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGECHURNSTATS_H_

// Diagnostic (KYTY_IMAGE_CHURN=<seconds>): who creates and who destroys texture-cache images.
// Every n seconds stdout gets the busiest create and destroy call stacks (executable-relative
// addresses, resolve them against the link map) and the image shapes created most often, so a
// cache that recreates the same images every frame shows where and which. Off: one load per call.

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
extern "C" __declspec(dllimport) unsigned short __stdcall RtlCaptureStackBackTrace(
    unsigned long frames_to_skip, unsigned long frames_to_capture, void** back_trace,
    unsigned long* back_trace_hash);
extern "C" char __ImageBase;
#endif

namespace Libs::Graphics::ImageChurnStats {

struct Shape {
	uint64_t address = 0;
	uint32_t width = 0, height = 0, format = 0, levels = 0;
	bool     operator==(const Shape&) const = default;
};
struct ShapeHash {
	size_t operator()(const Shape& s) const {
		return std::hash<uint64_t> {}(s.address * 31u ^ (uint64_t {s.width} << 40u) ^
		                              (uint64_t {s.height} << 20u) ^ (uint64_t {s.format} << 8u) ^
		                              s.levels);
	}
};

constexpr int Depth = 8;
struct Stack {
	std::array<uint64_t, Depth> frames {};
	uint32_t                    count = 0;
};

struct State {
	std::mutex                                      mutex;
	std::unordered_map<uint64_t, Stack>             created, destroyed;
	std::unordered_map<Shape, uint32_t, ShapeHash>  shapes;
	uint64_t                                        total_created = 0, total_destroyed = 0;
	std::chrono::steady_clock::time_point           next {};
};

inline int Interval() {
	static const int seconds = [] {
		const char* value = std::getenv("KYTY_IMAGE_CHURN");
		return value != nullptr ? std::max(1, std::atoi(value)) : 0;
	}();
	return seconds;
}

inline State& Get() {
	static State state;
	return state;
}

inline void Capture(std::unordered_map<uint64_t, Stack>& table) {
#if defined(_WIN32)
	void*         frames[Depth] {};
	unsigned long hash  = 0;
	const auto    count = RtlCaptureStackBackTrace(1, Depth, frames, &hash);
	const auto    base  = reinterpret_cast<uint64_t>(&__ImageBase);
	auto&         stack = table[hash];
	if (stack.count++ == 0) {
		for (unsigned i = 0; i < count; ++i) {
			const auto value = reinterpret_cast<uint64_t>(frames[i]);
			stack.frames[i]  = value >= base && value < base + 0x10000000u ? value - base : 0;
		}
	}
#else
	(void)table;
#endif
}

inline void Print(State& state) {
	const auto dump = [](const char* what, std::unordered_map<uint64_t, Stack>& table) {
		std::vector<const Stack*> order;
		for (const auto& [hash, stack]: table) order.push_back(&stack);
		std::ranges::sort(order, [](auto* a, auto* b) { return a->count > b->count; });
		for (size_t i = 0; i < std::min<size_t>(order.size(), 8); ++i) {
			std::printf("[churn] %s %u:", what, order[i]->count);
			for (const auto frame: order[i]->frames) std::printf(" %" PRIx64, frame);
			std::printf("\n");
		}
		table.clear();
	};
	std::printf("[churn] created %" PRIu64 " destroyed %" PRIu64 " distinct shapes %zu\n",
	            state.total_created, state.total_destroyed, state.shapes.size());
	dump("create", state.created);
	dump("destroy", state.destroyed);
	std::vector<std::pair<Shape, uint32_t>> shapes(state.shapes.begin(), state.shapes.end());
	std::ranges::sort(shapes, [](auto& a, auto& b) { return a.second > b.second; });
	for (size_t i = 0; i < std::min<size_t>(shapes.size(), 12); ++i) {
		const auto& [s, n] = shapes[i];
		std::printf("[churn] shape %u: %016" PRIx64 " %ux%u format %u levels %u\n", n, s.address,
		            s.width, s.height, s.format, s.levels);
	}
	state.shapes.clear();
	state.total_created = state.total_destroyed = 0;
	std::fflush(stdout);
}

inline void Tick(State& state) {
	const auto now = std::chrono::steady_clock::now();
	if (state.next.time_since_epoch().count() == 0) {
		state.next = now + std::chrono::seconds(Interval());
	} else if (now >= state.next) {
		state.next = now + std::chrono::seconds(Interval());
		Print(state);
	}
}

inline void Created(const Shape& shape) {
	if (Interval() == 0) return;
	auto&            state = Get();
	std::scoped_lock lock(state.mutex);
	state.total_created++;
	state.shapes[shape]++;
	Capture(state.created);
	Tick(state);
}

inline void Destroyed() {
	if (Interval() == 0) return;
	auto&            state = Get();
	std::scoped_lock lock(state.mutex);
	state.total_destroyed++;
	Capture(state.destroyed);
	Tick(state);
}


struct Desc {
	uint64_t address, size;
	uint32_t width, height, levels, layers, format, tile, block;
};

// Logs the first 48 distinct (requested, evicted) BC-alias pairs, and counts every eviction.
inline void AliasEvict(const Desc& r, const Desc& c, uint32_t binding) {
	if (Interval() == 0) return;
	static std::mutex                                        mutex;
	static std::unordered_map<uint64_t, uint64_t>            seen;
	std::scoped_lock                                         lock(mutex);
	auto& count = seen[r.address * 1000003u ^ c.address];
	if (count++ == 0 && seen.size() <= 48) {
		std::printf("[churn] bc-alias evict binding %#x: req %016" PRIx64 "+%" PRIx64
		            " %ux%u L%u x%u fmt %u tile %u bpb %u | cached %016" PRIx64 "+%" PRIx64
		            " %ux%u L%u x%u fmt %u tile %u bpb %u\n",
		            binding, r.address, r.size, r.width, r.height, r.levels, r.layers, r.format,
		            r.tile, r.block, c.address, c.size, c.width, c.height, c.levels, c.layers,
		            c.format, c.tile, c.block);
		std::fflush(stdout);
	}
}

} // namespace Libs::Graphics::ImageChurnStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGECHURNSTATS_H_
