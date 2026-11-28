#include "graphics/host_gpu/renderer/cache/srtReadStats.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::SrtReadStats {

namespace {

constexpr const char* SiteNames[] = {"other", "walker", "table", "const", "vertex", "live"};
constexpr const char* PathNames[] = {"none", "cq", "fused", "detached", "flush", "inplace", "mirror"};
static_assert(std::size(SiteNames) == static_cast<size_t>(Site::Count));
static_assert(std::size(PathNames) == static_cast<size_t>(Path::Count));

struct Cell {
	uint64_t count = 0, us = 0;
};

struct ProgramCell {
	uint64_t count = 0, us = 0, flush = 0;
	uint8_t  sites = 0;
};

// Only the GPU command thread reads GPU-dirty bytes through TryReadBufferBacking.
struct State {
	std::array<std::array<Cell, static_cast<size_t>(Path::Count)>, static_cast<size_t>(Site::Count)> cells {};
	std::array<uint64_t, static_cast<size_t>(Site::Count)> changed {};
	std::array<uint64_t, static_cast<size_t>(Site::Count)> bytes {};
	std::unordered_map<uint64_t, ProgramCell> programs;
	std::unordered_set<uint64_t>              pages;
	uint64_t                                  reads = 0;
	// Walker values: served by a readback, then found (or not) in the walk's flattened SRT.
	std::vector<uint32_t> walk_values;
	uint64_t              walk_in_flat = 0, walk_not_in_flat = 0, walk_zero = 0;
	std::chrono::steady_clock::time_point next = std::chrono::steady_clock::now() + std::chrono::seconds(10);
	uint64_t                              interval = 0;
};

State& Get() {
	static State state;
	return state;
}

void Report(State& s) {
	s.interval++;
	std::fprintf(stderr, "[srtgpu] interval %" PRIu64 ": %" PRIu64 " reads of GPU-dirty bytes, %zu distinct 4K pages\n",
	             s.interval, s.reads, s.pages.size());
	for (size_t site = 0; site < s.cells.size(); ++site) {
		uint64_t count = 0, us = 0;
		for (const auto& cell: s.cells[site]) {
			count += cell.count;
			us += cell.us;
		}
		if (count == 0) continue;
		char line[512];
		int  n = std::snprintf(line, sizeof(line), "[srtgpu]  site=%s n=%" PRIu64 " ms=%.1f changed=%" PRIu64 " bytes=%" PRIu64 " |",
		                       SiteNames[site], count, static_cast<double>(us) / 1000.0, s.changed[site], s.bytes[site]);
		for (size_t path = 0; path < s.cells[site].size() && n > 0 && n < static_cast<int>(sizeof(line)); ++path) {
			const auto& cell = s.cells[site][path];
			if (cell.count == 0) continue;
			n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %s %" PRIu64 "/%.1fms", PathNames[path], cell.count,
			                   static_cast<double>(cell.us) / 1000.0);
		}
		std::fprintf(stderr, "%s\n", line);
	}
	std::fprintf(stderr, "[srtgpu]  walker values: in flat %" PRIu64 " (zero %" PRIu64 "), not in flat %" PRIu64 "\n", s.walk_in_flat,
	             s.walk_zero, s.walk_not_in_flat);
	std::vector<std::pair<uint64_t, ProgramCell>> top(s.programs.begin(), s.programs.end());
	std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
	for (size_t i = 0; i < top.size() && i < 12; ++i) {
		std::fprintf(stderr, "[srtgpu]  program %016" PRIx64 " n=%" PRIu64 " ms=%.1f flush=%" PRIu64 " sites=%02x\n", top[i].first,
		             top[i].second.count, static_cast<double>(top[i].second.us) / 1000.0, top[i].second.flush, top[i].second.sites);
	}
	s.cells   = {};
	s.changed = {};
	s.bytes   = {};
	s.programs.clear();
	s.pages.clear();
	s.reads            = 0;
	s.walk_in_flat     = 0;
	s.walk_not_in_flat = 0;
	s.walk_zero        = 0;
}

} // namespace

bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SRTGPU_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

void NoteRead(uint64_t address, uint64_t size, uint64_t us, bool changed, bool mirror_hit) {
	auto&      s    = Get();
	const auto site = static_cast<size_t>(Detail::g_site);
	const auto path = mirror_hit ? Path::Mirror : Detail::g_path;
	auto&      cell = s.cells[site][static_cast<size_t>(path)];
	cell.count++;
	cell.us += us;
	s.changed[site] += changed ? 1u : 0u;
	s.bytes[site] += size;
	s.reads++;
	if (path != Path::None) {
		auto& program = s.programs[Detail::g_program];
		program.count++;
		program.us += us;
		program.flush += path == Path::Flush ? 1u : 0u;
		program.sites |= static_cast<uint8_t>(1u << site);
		s.pages.insert(address >> 12u);
	}
	const auto now = std::chrono::steady_clock::now();
	if (now >= s.next) {
		s.next = now + std::chrono::seconds(10);
		Report(s);
	}
}

void NoteWalkerValue(uint32_t value) {
	Get().walk_values.push_back(value);
}

void NoteWalkValues(std::span<const uint32_t> flat) {
	auto& s = Get();
	for (const auto value: s.walk_values) {
		if (value == 0) {
			s.walk_zero++;
		}
		if (std::ranges::find(flat, value) != flat.end()) {
			s.walk_in_flat++;
		} else {
			s.walk_not_in_flat++;
		}
	}
	s.walk_values.clear();
}

} // namespace Libs::Graphics::SrtReadStats
