#include "graphics/host_gpu/pageGenerations.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using Libs::Graphics::PageGenerations;

namespace {

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::fprintf(stderr, "PageGenerationsTests: failed: %s\n", what);
		g_failures++;
	}
}

// One tracker transition of `pages` to the final state `unstable` (the writer protocol).
void Transition(PageGenerations& table, const std::vector<uint64_t>& pages, bool unstable) {
	const auto before = table.Begin();
	for (const auto page: pages) table.Note(page, before, true);
	// ... the protection change happens here ...
	const auto after = table.Begin();
	for (const auto page: pages) table.Note(page, after, unstable);
}

void TestUnknownPagesAreUnstable() {
	PageGenerations table;
	const std::vector<uint64_t> pages {0x1234, 0x99999};
	Check(!table.Stable(pages, table.Epoch()), "never-noted pages read as stable");
	Check(table.ChangedSince(pages, table.Epoch() - 1u), "never-noted pages read as unchanged");
	const std::vector<uint64_t> outside {uint64_t {1} << 40u}; // past 44 address bits
	Transition(table, outside, false);
	Check(!table.Stable(outside, table.Epoch()), "a page outside the address space read as stable");
}

void TestSnapshotAndChange() {
	PageGenerations table;
	const std::vector<uint64_t> pages {0x100, 0x101, 0x5000};
	Transition(table, pages, false); // watched
	const auto epoch = table.Epoch();
	Check(table.Stable(pages, epoch), "watched pages are not stable");
	Check(!table.ChangedSince(pages, epoch), "unchanged pages read as changed (fast path)");
	// A transition elsewhere moves the epoch: the per-page check still vouches.
	Transition(table, {0x7777}, true);
	Check(!table.ChangedSince(pages, epoch), "a change elsewhere invalidated the snapshot");
	// A guest write fault on one page: it becomes CPU-dirty.
	Transition(table, {0x101}, true);
	Check(table.ChangedSince(pages, epoch), "a CPU-dirty page read as unchanged");
	// Watched again: changed since the snapshot all the same.
	Transition(table, {0x101}, false);
	Check(table.ChangedSince(pages, epoch), "a page dirtied and watched again read as unchanged");
	// A new snapshot vouches again.
	const auto later = table.Epoch();
	Check(table.Stable(pages, later) && !table.ChangedSince(pages, later), "new snapshot rejected");
	// Range forms.
	Check(table.Stable(0x100000, 0x2000, later), "range form disagrees");
	Check(!table.Stable(0x100000, 0x3000, later), "range form ignored an unknown page");
	table.Touch(0x100000, 1);
	Check(table.ChangedSince(0x100000, 4, later), "Touch did not mark the page changed");
}

// A reader that takes its epoch while a transition is between its two notes must not vouch.
void TestTransitionInProgress() {
	PageGenerations table;
	const std::vector<uint64_t> page {0x42};
	Transition(table, page, true); // CPU-dirty: the guest writes freely
	const auto before = table.Begin();
	table.Note(page[0], before, true);
	const auto reader = table.Epoch(); // reader starts, reads bytes the guest may still change
	const auto after  = table.Begin();
	table.Note(page[0], after, false); // watched now
	Check(!table.Stable(page, reader), "a page watched after the reader's epoch was vouched for");
}

// Pages are write-watched (stable) or dirty; content changes only while dirty. A reader's
// snapshot that the table vouches for must still hold the content it read.
void TestConcurrent() {
	PageGenerations              table;
	constexpr uint64_t           Pages = 64;
	std::vector<std::atomic<uint64_t>> content(Pages);
	std::atomic<bool>            stop {false};
	std::atomic<uint64_t>        wrong {0}, vouched {0};
	for (uint64_t p = 0; p < Pages; ++p) Transition(table, {p}, false);
	std::thread writer([&] {
		uint64_t seed = 1;
		while (!stop.load(std::memory_order_relaxed)) {
			seed       = seed * 6364136223846793005ull + 1442695040888963407ull;
			const auto p = (seed >> 33u) % Pages;
			Transition(table, {p}, true);                          // write fault: dirty
			content[p].fetch_add(1, std::memory_order_release);    // the guest writes
			content[p].fetch_add(1, std::memory_order_release);
			Transition(table, {p}, false);                         // upload: watched again
		}
	});
	std::vector<std::thread> readers;
	for (int r = 0; r < 3; ++r) {
		readers.emplace_back([&, r] {
			uint64_t seed = 77u + static_cast<uint64_t>(r);
			while (!stop.load(std::memory_order_relaxed)) {
				seed = seed * 6364136223846793005ull + 1442695040888963407ull;
				const std::vector<uint64_t> pages {(seed >> 33u) % Pages, (seed >> 40u) % Pages};
				const auto epoch = table.Epoch();
				const uint64_t a = content[pages[0]].load(std::memory_order_acquire);
				const uint64_t b = content[pages[1]].load(std::memory_order_acquire);
				if (!table.Stable(pages, epoch)) continue;
				for (int k = 0; k < 4; ++k) std::this_thread::yield();
				if (table.ChangedSince(pages, epoch)) continue;
				vouched.fetch_add(1, std::memory_order_relaxed);
				// The table says unchanged; re-read: content must be the same.
				const uint64_t a2 = content[pages[0]].load(std::memory_order_acquire);
				const uint64_t b2 = content[pages[1]].load(std::memory_order_acquire);
				if (table.ChangedSince(pages, epoch)) continue; // changed during the re-read
				if (a != a2 || b != b2) wrong.fetch_add(1, std::memory_order_relaxed);
			}
		});
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(1500));
	stop = true;
	writer.join();
	for (auto& reader: readers) reader.join();
	Check(vouched.load() > 0, "the concurrent test vouched for nothing");
	Check(wrong.load() == 0, "a vouched snapshot's content had changed");
	std::printf("PageGenerationsTests: concurrent: %llu vouched, %llu wrong\n",
	            static_cast<unsigned long long>(vouched.load()),
	            static_cast<unsigned long long>(wrong.load()));
}

} // namespace

int main() {
	TestUnknownPagesAreUnstable();
	TestSnapshotAndChange();
	TestTransitionInProgress();
	TestConcurrent();
	if (g_failures != 0) return 1;
	std::puts("PageGenerationsTests: all cases passed");
	return 0;
}
