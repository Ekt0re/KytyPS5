#ifndef KYTY_COMMON_REPORT_LINES_H_
#define KYTY_COMMON_REPORT_LINES_H_

// Extra lines for PerfSummary's existing reporter. A subsystem that wants a periodic line (and
// must not make `common` depend on it) registers a function returning that line; the reporter
// calls every registered function once per interval, on its own thread, and prints what they
// return. Header-only, so a test can drive it without the reporter.

#include <array>
#include <atomic>
#include <cstddef>
#include <string>

namespace Common::ReportLines {

// Returns one line without its trailing newline, or an empty string for nothing to say.
using Source = std::string (*)();

inline constexpr size_t MaxSources = 8;

inline std::array<std::atomic<Source>, MaxSources>& Sources() noexcept {
	static std::array<std::atomic<Source>, MaxSources> sources {};
	return sources;
}

// False when all slots are taken. Registering the same function twice keeps one entry.
inline bool Register(Source source) noexcept {
	for (auto& slot: Sources()) {
		Source expected = nullptr;
		if (slot.compare_exchange_strong(expected, source) || expected == source) {
			return true;
		}
	}
	return false;
}

// Every registered source's line, each followed by a newline. Empty when none is registered.
[[nodiscard]] inline std::string Collect() {
	std::string text;
	for (auto& slot: Sources()) {
		if (const Source source = slot.load(); source != nullptr) {
			if (const auto line = source(); !line.empty()) {
				text += line;
				text += '\n';
			}
		}
	}
	return text;
}

} // namespace Common::ReportLines

#endif // KYTY_COMMON_REPORT_LINES_H_
