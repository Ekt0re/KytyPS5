#include "graphics/host_gpu/renderer/cache/srtReadStats.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <string>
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

struct Write {
	uint64_t begin = 0, end = 0, program = 0, op = 0;
};

struct FlushKey {
	uint64_t program = 0, address = 0;
	bool     operator==(const FlushKey&) const = default;
};
struct FlushKeyHash {
	size_t operator()(const FlushKey& k) const { return std::hash<uint64_t> {}(k.program * 0x9e3779b97f4a7c15ull ^ k.address); }
};

struct FlushProgram {
	uint64_t reads = 0, us = 0, unsubmitted = 0, device = 0, producer_found = 0, distance = 0;
	uint64_t same_address = 0, same_value = 0, changed = 0;
	std::unordered_map<uint64_t, uint64_t> producers; // producer program -> reads
};

// Only the GPU command thread reads GPU-dirty bytes through TryReadBufferBacking.
struct State {
	std::vector<Write> writes = std::vector<Write>(8192);
	uint64_t           write_next = 0, op = 0, writer = 0;
	Write              address_write {};
	bool               flush_unsubmitted = false, flush_device = false;
	std::unordered_map<FlushKey, uint32_t, FlushKeyHash> last_values;
	std::unordered_map<uint64_t, FlushProgram>          flush_programs;
	uint64_t                                            detail_lines = 0;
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
	for (const auto& [program, f]: s.flush_programs) {
		if (f.us < 20000) continue;
		std::string producers;
		std::vector<std::pair<uint64_t, uint64_t>> list(f.producers.begin(), f.producers.end());
		std::ranges::sort(list, [](const auto& a, const auto& b) { return a.second > b.second; });
		for (size_t i = 0; i < list.size() && i < 4; ++i) {
			char item[64];
			std::snprintf(item, sizeof(item), " %016" PRIx64 "x%" PRIu64, list[i].first, list[i].second);
			producers += item;
		}
		std::fprintf(stderr,
		             "[srtgpu]  flush program %016" PRIx64 " reads=%" PRIu64 " ms=%.1f unsubmitted=%" PRIu64 " device_addr=%" PRIu64
		             " producer_found=%" PRIu64 " mean_ops_between=%.1f same_addr_as_before=%" PRIu64 " same_value=%" PRIu64
		             " changed=%" PRIu64 " producers:%s\n",
		             program, f.reads, static_cast<double>(f.us) / 1000.0, f.unsubmitted, f.device, f.producer_found,
		             f.producer_found ? static_cast<double>(f.distance) / static_cast<double>(f.producer_found) : 0.0,
		             f.same_address, f.same_value, f.changed, producers.c_str());
	}
	s.flush_programs.clear();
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

void SetWriter(uint64_t program) noexcept {
	Get().writer = program;
}

void NoteWrite(uint64_t begin, uint64_t end) {
	auto& s = Get();
	s.writes[s.write_next++ % s.writes.size()] = {begin, end, s.writer, s.op};
}

void NoteAddressWrite() {
	auto& s         = Get();
	s.address_write = {0, 0, s.writer, s.op};
}

void NoteOpEnd() noexcept {
	auto& s  = Get();
	s.writer = 0;
	s.op++;
}

void NoteFlushReason(bool unsubmitted, bool device_address) noexcept {
	auto& s             = Get();
	s.flush_unsubmitted = unsubmitted;
	s.flush_device      = device_address;
}

void NoteRead(uint64_t address, uint64_t size, uint64_t us, bool changed, bool mirror_hit,
              uint32_t value, uint32_t before) {
	auto&      s    = Get();
	const auto site = static_cast<size_t>(Detail::g_site);
	const auto path = mirror_hit ? Path::Mirror : Detail::g_path;
	if (path == Path::Flush) {
		auto& f = s.flush_programs[Detail::g_program];
		f.reads++;
		f.us += us;
		f.changed += changed ? 1u : 0u;
		f.unsubmitted += s.flush_unsubmitted ? 1u : 0u;
		f.device += s.flush_device ? 1u : 0u;
		// The newest recorded write that overlaps the bytes read.
		const Write* producer = nullptr;
		const auto   count    = std::min<uint64_t>(s.write_next, s.writes.size());
		for (uint64_t i = 0; i < count; ++i) {
			const auto& w = s.writes[(s.write_next - 1 - i) % s.writes.size()];
			if (w.begin < address + size && address < w.end) {
				producer = &w;
				break;
			}
		}
		if (producer == nullptr && s.flush_device) producer = &s.address_write;
		uint64_t producer_program = UINT64_MAX, distance = 0;
		if (producer != nullptr) {
			f.producer_found++;
			distance = s.op - producer->op;
			f.distance += distance;
			producer_program = producer->program;
			f.producers[producer_program]++;
		}
		const FlushKey key {Detail::g_program, address};
		if (const auto found = s.last_values.find(key); found != s.last_values.end()) {
			f.same_address++;
			f.same_value += found->second == value ? 1u : 0u;
		}
		s.last_values[key] = value;
		if (s.detail_lines < 400) {
			s.detail_lines++;
			std::fprintf(stderr,
			             "[srtgpu-flush] op=%" PRIu64 " consumer=%016" PRIx64 " site=%s addr=0x%016" PRIx64 " size=%" PRIu64
			             " value=0x%08x before=0x%08x unsubmitted=%d device_addr=%d producer=%016" PRIx64 " ops_between=%" PRIu64
			             " ms=%.2f\n",
			             s.op, Detail::g_program, SiteNames[site], address, size, value, before, s.flush_unsubmitted ? 1 : 0,
			             s.flush_device ? 1 : 0, producer_program, distance, static_cast<double>(us) / 1000.0);
		}
	}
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
