#ifndef EMULATOR_INCLUDE_EMULATOR_COMMON_BOUNDEDUSELEDGER_H_
#define EMULATOR_INCLUDE_EMULATOR_COMMON_BOUNDEDUSELEDGER_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace Common {

// A fixed-size ledger of records keyed by a 64-bit id. Records are appended once, up to Capacity;
// a later id is dropped rather than evicting an earlier one, while an id already present can always
// be found and counted. Kept free of logging and devices so its bounds and counting can be tested
// directly. Entry must expose `hash` and `count` fields; the caller fills in the rest.
template <typename Entry, size_t MaxEntries>
class BoundedUseLedger {
public:
	static constexpr size_t Capacity = MaxEntries;

	[[nodiscard]] Entry* Find(uint64_t hash) noexcept {
		for (size_t i = 0; i < m_size; ++i) {
			if (m_entries[i].hash == hash) return &m_entries[i];
		}
		return nullptr;
	}

	[[nodiscard]] const Entry* Find(uint64_t hash) const noexcept {
		for (size_t i = 0; i < m_size; ++i) {
			if (m_entries[i].hash == hash) return &m_entries[i];
		}
		return nullptr;
	}

	// Appends a fresh record; nullptr when the ledger is full. The caller checks Find first, so a
	// repeat key counts as a use instead of taking a second slot.
	[[nodiscard]] Entry* Add(uint64_t hash) noexcept {
		if (m_size == Capacity) return nullptr;
		auto& entry = m_entries[m_size++];
		entry       = {};
		entry.hash  = hash;
		return &entry;
	}

	// Increments the use count of an existing record; returns zero when the key is absent.
	[[nodiscard]] uint32_t NoteUse(uint64_t hash) noexcept {
		auto* entry = Find(hash);
		if (entry == nullptr) return 0;
		return ++entry->count;
	}

	[[nodiscard]] size_t Size() const noexcept { return m_size; }
	[[nodiscard]] Entry& operator[](size_t index) noexcept { return m_entries[index]; }
	[[nodiscard]] const Entry& operator[](size_t index) const noexcept { return m_entries[index]; }

private:
	std::array<Entry, Capacity> m_entries {};
	size_t                      m_size = 0;
};

} // namespace Common

#endif // EMULATOR_INCLUDE_EMULATOR_COMMON_BOUNDEDUSELEDGER_H_
