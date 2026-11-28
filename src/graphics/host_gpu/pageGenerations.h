#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEGENERATIONS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEGENERATIONS_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace Libs::Graphics {

// Per-page change generations of guest memory, for caches that want to know cheaply whether
// bytes they read earlier can have changed (lookahead revalidation, content-keyed draw caches).
//
// Every 4 KiB page has one word: (generation << 1) | unstable.
// - generation: the global epoch at the page's last state change.
// - unstable: the page is CPU-dirty (not write-watched: guest writes do not fault, so they are not
//   seen) or GPU-dirty (the GPU owns bytes guest memory does not hold yet), or its state is not
//   known (never tracked, freshly mapped). Only stable pages can be vouched for.
// Writer protocol (RegionManager, under its region lock, for the pages a transition changes):
//   const auto before = Begin(); Note(page, before, true) ...;   // 1. unstable, BEFORE protection changes
//   ... change dirty bits and page protection ...
//   const auto after = Begin(); Note(page, after, final) ...;    // 2. final state, AFTER protection changes
// So a stable word with generation <= E proves the page was write-watched before a reader took
// epoch E (the generation's Begin() came after the protection change), and any later guest write
// faults and notes the page unstable before the write goes through.
//
// Reader protocol (any thread, no lock):
//   const uint64_t epoch = table.Epoch();                  // 1. BEFORE reading the bytes
//   ... read the bytes ...
//   if (table.Stable(pages, epoch)) keep {pages, epoch};   // 2. every page stable since epoch
//   ...
//   if (!table.ChangedSince(pages, epoch)) the bytes are still the same.  // 3. later
// Writes that bypass the tracker (the emulator writing a watched page through the backing alias)
// are not seen: users that need certainty keep a byte check behind a verify switch.
//
// Lookups of never-noted pages read as unstable and never allocate. Header-only, no platform code.
class PageGenerations {
public:
	static constexpr uint64_t PageBits    = 12;                       // TRACKER_PAGE_SIZE
	static constexpr uint64_t AddressBits = 44;                       // TRACKER_ADDRESS_SIZE
	static constexpr uint64_t LeafBits    = 10;                       // 1024 pages = 4 MiB
	static constexpr uint64_t MidBits     = 8;                        // 256 leaves = 1 GiB
	static constexpr uint64_t TopBits     = AddressBits - PageBits - LeafBits - MidBits; // 14

	PageGenerations() = default;
	~PageGenerations() {
		for (auto& mid: m_top) {
			if (auto* table = mid.load(std::memory_order_relaxed)) {
				for (auto& leaf: table->leaves) delete leaf.load(std::memory_order_relaxed);
				delete table;
			}
		}
	}
	PageGenerations(const PageGenerations&)            = delete;
	PageGenerations& operator=(const PageGenerations&) = delete;

	// The emulator's table.
	static PageGenerations& Global() {
		static PageGenerations table;
		return table;
	}

	[[nodiscard]] static uint64_t PageOf(uint64_t address) { return address >> PageBits; }
	// The pages of [address, address + size), appended (not deduplicated).
	static void AppendPages(uint64_t address, uint64_t size, std::vector<uint64_t>& pages) {
		if (size == 0) return;
		for (auto page = PageOf(address); page <= PageOf(address + size - 1u); ++page) {
			pages.push_back(page);
		}
	}

	// Off by default: the tracker notes nothing until a user enables the table (pages noted
	// before stay unstable, so enabling late is safe).
	void               Enable() { m_enabled.store(true, std::memory_order_release); }
	[[nodiscard]] bool Enabled() const { return m_enabled.load(std::memory_order_relaxed); }

	// The current epoch (acquire). Take it before reading the bytes a snapshot covers.
	[[nodiscard]] uint64_t Epoch() const { return m_epoch.load(std::memory_order_acquire); }

	// Writer side (see the protocol above): a new epoch, then Note() each page.
	uint64_t Begin() { return m_epoch.fetch_add(1, std::memory_order_acq_rel) + 1; }
	void     Note(uint64_t page, uint64_t epoch, bool unstable) {
		if (auto* word = Word(page, true)) {
			word->store((epoch << 1u) | (unstable ? 1u : 0u), std::memory_order_release);
		}
	}
	// Pages [first, first + count) of a region whose first page is base_page; unstable(i) says
	// whether page i of the region is unstable after the transition.
	template <typename Unstable>
	void NoteRun(uint64_t base_page, uint64_t first, uint64_t last, uint64_t epoch,
	             Unstable&& unstable) {
		for (auto i = first; i < last; ++i) Note(base_page + i, epoch, unstable(i));
	}
	// [address, address + size) changed in a way the tracker did not see (a mapping change): its
	// pages are bumped and unstable until their next tracked transition.
	void Touch(uint64_t address, uint64_t size) {
		if (size == 0) return;
		const auto epoch = Begin();
		for (auto page = PageOf(address); page <= PageOf(address + size - 1u); ++page) {
			Note(page, epoch, true);
		}
	}

	// Reader side. Whether every page is stable and unchanged since epoch.
	[[nodiscard]] bool Stable(std::span<const uint64_t> pages, uint64_t epoch) const {
		for (const auto page: pages) {
			const auto* word = Word(page, false);
			if (word == nullptr) return false;
			const auto value = word->load(std::memory_order_acquire);
			if ((value & 1u) != 0 || (value >> 1u) > epoch) return false;
		}
		return true;
	}
	[[nodiscard]] bool Stable(uint64_t address, uint64_t size, uint64_t epoch) const {
		if (size == 0) return true;
		for (auto page = PageOf(address); page <= PageOf(address + size - 1u); ++page) {
			const uint64_t one[] = {page};
			if (!Stable(one, epoch)) return false;
		}
		return true;
	}
	// For pages that were Stable(pages, epoch) when the snapshot was made: whether any of them
	// may have changed since. Nothing at all changed when the global epoch is still epoch.
	[[nodiscard]] bool ChangedSince(std::span<const uint64_t> pages, uint64_t epoch) const {
		if (Epoch() == epoch) return false;
		return !Stable(pages, epoch);
	}
	[[nodiscard]] bool ChangedSince(uint64_t address, uint64_t size, uint64_t epoch) const {
		if (Epoch() == epoch) return false;
		return !Stable(address, size, epoch);
	}

private:
	struct Leaf {
		std::atomic<uint64_t> words[uint64_t {1} << LeafBits];
		Leaf() {
			for (auto& word: words) word.store(1u, std::memory_order_relaxed); // unstable, gen 0
		}
	};
	struct Mid {
		std::atomic<Leaf*> leaves[uint64_t {1} << MidBits] {};
	};

	template <typename T>
	static T* Load(std::atomic<T*>& slot, bool create) {
		auto* value = slot.load(std::memory_order_acquire);
		if (value != nullptr || !create) return value;
		auto* fresh = new T();
		if (slot.compare_exchange_strong(value, fresh, std::memory_order_acq_rel)) return fresh;
		delete fresh;
		return value;
	}

	[[nodiscard]] std::atomic<uint64_t>* Word(uint64_t page, bool create) const {
		if ((page >> (AddressBits - PageBits)) != 0) return nullptr;
		const auto top  = page >> (LeafBits + MidBits);
		const auto mid  = (page >> LeafBits) & ((uint64_t {1} << MidBits) - 1u);
		const auto leaf = page & ((uint64_t {1} << LeafBits) - 1u);
		auto*      m    = Load(m_top[top], create);
		if (m == nullptr) return nullptr;
		auto* l = Load(m->leaves[mid], create);
		if (l == nullptr) return nullptr;
		return &l->words[leaf];
	}

	std::atomic<uint64_t>     m_epoch {1};
	std::atomic<bool>         m_enabled {false};
	mutable std::atomic<Mid*> m_top[uint64_t {1} << TopBits] {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEGENERATIONS_H_
