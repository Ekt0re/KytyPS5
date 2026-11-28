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

struct Site {
	uint64_t pc       = 0;
	uint64_t ret[2]   = {0, 0};
	bool     write    = false;
};

struct Pending {
	Site     site;
	bool     active      = false;
	bool     readback    = false;
	uint64_t vaddr       = 0;
	uint64_t buffer      = 0;
	uint64_t buffer_size = 0;
};

inline thread_local Pending t_pending {};

// Guest fault handler, guest thread, before the GPU fault handling.
inline void Begin(const Site& site, uint64_t vaddr) noexcept {
	t_pending          = {};
	t_pending.site     = site;
	t_pending.active   = true;
	t_pending.vaddr    = vaddr;
}

// Buffer cache, caller side, after its synchronous readback command ran.
inline void NoteReadback(uint64_t buffer, uint64_t buffer_size) noexcept {
	if (t_pending.active) {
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
		            " buf=0x%" PRIx64 "+0x%" PRIx64 "\n",
		            e.site.pc, e.site.ret[0], e.site.ret[1], e.site.write ? "W" : "R", e.faults,
		            e.readbacks, e.rb_us, e.us, e.vaddr, e.buffer, e.buffer_size);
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
		            e.site.pc, e.site.ret[0], e.site.ret[1], e.site.write ? "W" : "R",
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
	                     (pending.site.write ? 1u : 0u);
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
		table.readbacks++;
		table.rb_us += elapsed_us;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now >= table.next_print) {
		table.next_print = now + std::chrono::seconds(10);
		PrintLocked(table);
	}
}

} // namespace Common::GuestFaultPcs

#endif /* KYTY_COMMON_GUEST_FAULT_PCS_H_ */
