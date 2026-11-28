#ifndef KYTY_COMMON_GUEST_FAULT_PCS_H_
#define KYTY_COMMON_GUEST_FAULT_PCS_H_

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

// Diagnostic, KYTY_GUEST_FAULT_PCS=1 (off by default; off, every hook is one relaxed static
// load): which guest instructions take the page faults that make a guest thread wait for a GPU
// buffer copy-back. The guest fault handler records the faulting pc and the first two
// return-address-like stack words in the main program's range; the buffer cache says whether
// the access needed a readback (GPU-dirty page) and which buffer it hit. Every 10 s one
// "[gfpc] ..." line per hot site (top 24 by wait time) and one total line, cumulative.
namespace Common::GuestFaultPcs {

[[nodiscard]] inline bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_GUEST_FAULT_PCS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

// KYTY_PRODUCER_CENSUS=1 (diagnostic, off by default; cheap enough for attribution runs but not
// for timing): every synchronous GPU->CPU download, whatever asked for it, is attributed to the
// GPU writer of its first page (the writer table below) and summed per producer and per origin.
// "[census]" lines every 10 s, cumulative, top 30 producers by wait time.
[[nodiscard]] inline bool CensusEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PRODUCER_CENSUS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

// Writer tracking runs when either diagnostic is on.
[[nodiscard]] inline bool WritersEnabled() noexcept {
	return Enabled() || CensusEnabled();
}

struct Site {
	uint64_t pc       = 0;
	uint64_t ret[2]   = {0, 0};
	bool     write    = false;
	bool     gpu      = false; // the fault was taken on the GPU command thread
};

inline thread_local bool t_gpu_thread = false;

// GPU thread: the last GPU writer of each 16 KiB page (direct-mapped, collisions overwrite), and
// a ring of the last large writes (over 1 MiB), so a guest readback can name what made its page
// GPU-dirty. Tags: 'P' a dispatch (program hash), 'D' a draw or other op without a program,
// 'F' a fill, 'C' a copy (DmaData), 'A' device-address stores found by the page scan.
struct Writer {
	uint64_t page    = ~0ull;
	uint64_t program = 0;
	char     tag     = '?';
};

struct WriterTable {
	static constexpr uint64_t PageShift = 14;
	static constexpr uint64_t Slots     = uint64_t {1} << 18u;
	std::vector<Writer>       pages;
	struct Big {
		uint64_t begin = 0, end = 0, program = 0;
		char     tag   = '?';
	};
	Big      big[64];
	uint32_t big_next = 0;
	char     next_tag = 0; // set around fills and copies
};

inline WriterTable g_writers {};

inline void SetNextWriteTag(char tag) noexcept {
	g_writers.next_tag = tag;
}

inline void NoteWriter(uint64_t begin, uint64_t end, uint64_t program, char tag) {
	auto& table = g_writers;
	if (table.next_tag != 0) {
		tag = table.next_tag;
	}
	if (end - begin > (uint64_t {1} << 20u)) {
		table.big[table.big_next++ % 64] = {begin, end, program, tag};
		return;
	}
	if (table.pages.empty()) {
		table.pages.resize(WriterTable::Slots);
	}
	for (uint64_t page = begin >> WriterTable::PageShift; page <= (end - 1) >> WriterTable::PageShift;
	     page++) {
		table.pages[page & (WriterTable::Slots - 1)] = {page, program, tag};
	}
}

[[nodiscard]] inline Writer LookupWriter(uint64_t vaddr) {
	auto&      table = g_writers;
	const auto page  = vaddr >> WriterTable::PageShift;
	if (!table.pages.empty()) {
		const auto& slot = table.pages[page & (WriterTable::Slots - 1)];
		if (slot.page == page) {
			return slot;
		}
	}
	for (uint32_t i = 0; i < 64; i++) {
		const auto& big = table.big[(table.big_next - 1 - i) % 64];
		if (vaddr >= big.begin && vaddr < big.end) {
			return {page, big.program, static_cast<char>(big.tag | 0x20)}; // lower case: large write
		}
	}
	return {};
}

struct Pending {
	Site     site;
	bool     active      = false;
	bool     readback    = false;
	uint64_t vaddr       = 0;
	uint64_t buffer      = 0;
	uint64_t buffer_size = 0;
	Writer   writer;
};

inline thread_local Pending t_pending {};

// Guest fault handler, guest thread, before the GPU fault handling.
inline void Begin(const Site& site, uint64_t vaddr) noexcept {
	t_pending          = {};
	t_pending.site     = site;
	t_pending.site.gpu = t_gpu_thread;
	t_pending.active   = true;
	t_pending.vaddr    = vaddr;
}

// Buffer cache, caller side, after its synchronous readback command ran.
inline void NoteReadback(uint64_t buffer, uint64_t buffer_size, const Writer& writer) noexcept {
	if (t_pending.active) {
		t_pending.writer      = writer;
		t_pending.readback    = true;
		t_pending.buffer      = buffer;
		t_pending.buffer_size = buffer_size;
	}
}

struct Entry {
	Site     site;
	uint64_t faults      = 0;
	uint64_t readbacks   = 0;
	uint64_t us          = 0;
	uint64_t rb_us       = 0;
	uint64_t vaddr       = 0;
	uint64_t buffer      = 0;
	uint64_t buffer_size = 0;
	Writer   writer;
};

struct Table {
	std::mutex                                 mutex;
	std::unordered_map<uint64_t, Entry>        entries;
	std::chrono::steady_clock::time_point      next_print = std::chrono::steady_clock::now() +
	                                                   std::chrono::seconds(10);
	uint64_t                                   faults = 0, readbacks = 0, us = 0, rb_us = 0;
};

inline Table g_table {};

inline void PrintLocked(Table& table) {
	std::vector<const Entry*> sorted;
	sorted.reserve(table.entries.size());
	for (const auto& [key, entry]: table.entries) {
		sorted.push_back(&entry);
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const Entry* a, const Entry* b) { return a->rb_us > b->rb_us; });
	std::printf("[gfpc] total faults=%" PRIu64 " readbacks=%" PRIu64 " us=%" PRIu64
	            " rb_us=%" PRIu64 " sites=%zu\n",
	            table.faults, table.readbacks, table.us, table.rb_us, table.entries.size());
	const size_t count = std::min<size_t>(sorted.size(), 24);
	for (size_t i = 0; i < count; i++) {
		const auto& e = *sorted[i];
		std::printf("[gfpc] pc=0x%" PRIx64 " r1=0x%" PRIx64 " r2=0x%" PRIx64 " %s faults=%" PRIu64
		            " readbacks=%" PRIu64 " rb_us=%" PRIu64 " us=%" PRIu64 " vaddr=0x%" PRIx64
		            " buf=0x%" PRIx64 "+0x%" PRIx64 " w=%c:%016" PRIx64 "\n",
		            e.site.pc, e.site.ret[0], e.site.ret[1],
		            e.site.gpu ? (e.site.write ? "GW" : "GR") : (e.site.write ? "W" : "R"), e.faults,
		            e.readbacks, e.rb_us, e.us, e.vaddr, e.buffer, e.buffer_size, e.writer.tag,
		            e.writer.program);
	}
	// Faults that waited without a copy-back (zero-copy fences, chunk fences, write-backs).
	std::sort(sorted.begin(), sorted.end(), [](const Entry* a, const Entry* b) {
		return a->us - a->rb_us > b->us - b->rb_us;
	});
	const size_t other = std::min<size_t>(sorted.size(), 12);
	for (size_t i = 0; i < other; i++) {
		const auto& e = *sorted[i];
		std::printf("[gfpc-norb] pc=0x%" PRIx64 " r1=0x%" PRIx64 " r2=0x%" PRIx64
		            " %s faults=%" PRIu64 " norb_us=%" PRIu64 "\n",
		            e.site.pc, e.site.ret[0], e.site.ret[1],
		            e.site.gpu ? (e.site.write ? "GW" : "GR") : (e.site.write ? "W" : "R"),
		            e.faults - e.readbacks, e.us - e.rb_us);
	}
	std::fflush(stdout);
}

// Guest fault handler, guest thread, after the GPU fault handling returned.
inline void End(uint64_t elapsed_us) {
	if (!t_pending.active) {
		return;
	}
	const auto pending = t_pending;
	t_pending.active   = false;
	const uint64_t key = pending.site.pc * 0x9E3779B97F4A7C15ull ^ pending.site.ret[0] * 31u ^
	                     (pending.site.write ? 1u : 0u) ^ (pending.site.gpu ? 2u : 0u);
	auto&           table = g_table;
	std::lock_guard lock(table.mutex);
	auto&           entry = table.entries[key];
	entry.site            = pending.site;
	entry.faults++;
	entry.us += elapsed_us;
	table.faults++;
	table.us += elapsed_us;
	if (pending.readback) {
		entry.readbacks++;
		entry.rb_us += elapsed_us;
		entry.vaddr       = pending.vaddr;
		entry.buffer      = pending.buffer;
		entry.buffer_size = pending.buffer_size;
		entry.writer      = pending.writer;
		table.readbacks++;
		table.rb_us += elapsed_us;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now >= table.next_print) {
		table.next_print = now + std::chrono::seconds(10);
		PrintLocked(table);
	}
}

// GPU thread only.
struct CensusEntry {
	uint64_t program = 0;
	char     tag     = '?';
	uint64_t downloads = 0, us = 0, bytes = 0;
	uint64_t by_origin_us[8] {};
	uint64_t by_origin_n[8] {};
};

struct Census {
	std::unordered_map<uint64_t, CensusEntry> entries;
	std::chrono::steady_clock::time_point     next_print = std::chrono::steady_clock::now() +
	                                                   std::chrono::seconds(10);
	uint64_t downloads = 0, us = 0;
};

inline Census g_census {};

inline void CensusNote(const Writer& writer, uint32_t origin, uint64_t us, uint64_t bytes) {
	auto&          census = g_census;
	const uint64_t key    = writer.program * 131u + static_cast<uint8_t>(writer.tag);
	auto&          entry  = census.entries[key];
	entry.program         = writer.program;
	entry.tag             = writer.tag;
	entry.downloads++;
	entry.us += us;
	entry.bytes += bytes;
	entry.by_origin_us[origin & 7u] += us;
	entry.by_origin_n[origin & 7u]++;
	census.downloads++;
	census.us += us;
	const auto now = std::chrono::steady_clock::now();
	if (now < census.next_print) {
		return;
	}
	census.next_print = now + std::chrono::seconds(10);
	std::vector<const CensusEntry*> sorted;
	for (const auto& [k, e]: census.entries) {
		sorted.push_back(&e);
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const CensusEntry* a, const CensusEntry* b) { return a->us > b->us; });
	std::printf("[census] total downloads=%" PRIu64 " us=%" PRIu64 " producers=%zu "
	            "(origins: other guest srt pm4 cmdwr args shader tex)\n",
	            census.downloads, census.us, census.entries.size());
	for (size_t i = 0; i < std::min<size_t>(sorted.size(), 30); i++) {
		const auto& e = *sorted[i];
		std::printf("[census] w=%c:%016" PRIx64 " n=%" PRIu64 " us=%" PRIu64 " bytes=%" PRIu64
		            " us_by_origin=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64
		            "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "\n",
		            e.tag, e.program, e.downloads, e.us, e.bytes, e.by_origin_us[0],
		            e.by_origin_us[1], e.by_origin_us[2], e.by_origin_us[3], e.by_origin_us[4],
		            e.by_origin_us[5], e.by_origin_us[6], e.by_origin_us[7]);
	}
	std::fflush(stdout);
}

} // namespace Common::GuestFaultPcs

#endif /* KYTY_COMMON_GUEST_FAULT_PCS_H_ */
