#include "graphics/host_gpu/renderer/pipeline/srtGpuForward.h"

#include "common/runtimeToggles.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace Libs::Graphics::SrtGpuForward {

namespace {

struct Deferred {
	uint32_t flat     = 0;
	uint64_t address  = 0;
	uint32_t expected = 0;
};

thread_local Mode                  t_active = Mode::Off;
thread_local bool                  t_branch = false, t_branch_unknown = false, t_forward = false;
thread_local std::vector<Deferred> t_deferred;

std::array<uint64_t, static_cast<size_t>(Counter::Count)> g_counters {};
auto     g_next = std::chrono::steady_clock::now() + std::chrono::seconds(10);
uint64_t g_last_checked = 0, g_last_mismatches = 0;

} // namespace

Mode EnvMode() noexcept {
	static const Mode mode = [] {
		const char* value = std::getenv("KYTY_SRT_GPU_FORWARD");
		if (value == nullptr || value[0] == '\0' || value[0] == '0') return Mode::Off;
		return value[0] == 'v' ? Mode::Verify : Mode::On;
	}();
	return mode;
}

Mode BranchEnvMode() noexcept {
	static const Mode mode = [] {
		const char* value = std::getenv("KYTY_SRT_BRANCH_UNION");
		if (value == nullptr || value[0] == '\0' || value[0] == '0') return Mode::Off;
		return value[0] == 'v' ? Mode::Verify : Mode::On;
	}();
	return mode;
}

Mode BranchRefresh() noexcept {
	static Mode     mode  = BranchEnvMode();
	static uint32_t calls = 0;
	if (BranchEnvMode() == Mode::Off) return Mode::Off;
	if ((calls++ & 0xffu) == 0 && Common::RuntimeToggles::Enabled()) {
		const int toggle = Common::RuntimeToggles::Find("srt_branch_union");
		mode             = toggle < 0 ? BranchEnvMode() : toggle == 0 ? Mode::Off : BranchEnvMode();
	}
	return mode;
}

void SetBranchActive(bool active) noexcept {
	t_branch         = active;
	t_branch_unknown = false;
}

bool BranchActive() noexcept {
	return t_branch;
}

void NoteBranchUnknown() noexcept {
	t_branch_unknown = true;
}

bool TakeBranchUnknown() noexcept {
	return std::exchange(t_branch_unknown, false);
}

Mode Refresh() noexcept {
	static Mode     mode  = EnvMode();
	static uint32_t calls = 0;
	if (EnvMode() == Mode::Off) return Mode::Off;
	if ((calls++ & 0xffu) == 0 && Common::RuntimeToggles::Enabled()) {
		const int toggle = Common::RuntimeToggles::Find("srt_gpu_forward");
		mode             = toggle < 0 ? EnvMode() : toggle == 0 ? Mode::Off : EnvMode();
	}
	return mode;
}

Scope::Scope(Mode mode, bool forward) noexcept {
	t_active  = mode;
	t_forward = forward;
	t_deferred.clear();
}

Scope::~Scope() {
	t_active = Mode::Off;
	t_deferred.clear();
}

void Scope::Take(std::vector<Entry>& entries, std::vector<uint32_t>& expected) {
	entries.clear();
	expected.clear();
	if (t_deferred.empty()) return;
	// A walk that restarts reads a word again; keep one entry per word, the last one.
	std::ranges::stable_sort(t_deferred, {}, &Deferred::flat);
	for (size_t i = 0; i < t_deferred.size(); ++i) {
		if (i + 1 < t_deferred.size() && t_deferred[i + 1].flat == t_deferred[i].flat) continue;
		entries.emplace_back(t_deferred[i].flat, t_deferred[i].address);
		expected.push_back(t_deferred[i].expected);
	}
	t_deferred.clear();
}

Mode Active() noexcept {
	return t_active;
}

bool ForwardAllowed() noexcept {
	return t_forward;
}

void Defer(uint32_t flat_offset, uint64_t address, uint32_t expected) {
	t_deferred.push_back({flat_offset, address, expected});
}

void Add(Counter counter, uint64_t value) noexcept {
	g_counters[static_cast<size_t>(counter)] += value;
}

void Report(uint64_t checked, uint64_t mismatches) {
	const auto now = std::chrono::steady_clock::now();
	if (now < g_next) return;
	g_next = now + std::chrono::seconds(10);
	auto c = [](Counter counter) { return g_counters[static_cast<size_t>(counter)]; };
	std::fprintf(stderr,
	             "[srtgpu-union] mode=%d union_walks=%" PRIu64 " unknown_loads=%" PRIu64 " fallbacks=%" PRIu64
	             " verified=%" PRIu64 " mismatches=%" PRIu64 " null_ranges=%" PRIu64 "\n",
	             static_cast<int>(BranchRefresh()), c(Counter::UnionWalks), c(Counter::UnionUnknowns),
	             c(Counter::UnionFallbacks), c(Counter::UnionVerified), c(Counter::UnionMismatches),
	             c(Counter::UnionNullRanges));
	std::fprintf(stderr,
	             "[srtgpu-fwd] mode=%d walks=%" PRIu64 " walks_deferred=%" PRIu64 " words_deferred=%" PRIu64
	             " copied=%" PRIu64 " cpu_fallback=%" PRIu64 " verified=%" PRIu64 " mismatches=%" PRIu64 "\n",
	             static_cast<int>(Refresh()), c(Counter::Walks), c(Counter::WalksDeferred), c(Counter::Deferred),
	             c(Counter::Copied), c(Counter::CpuFallback), checked - g_last_checked, mismatches - g_last_mismatches);
	g_counters       = {};
	g_last_checked   = checked;
	g_last_mismatches = mismatches;
}

} // namespace Libs::Graphics::SrtGpuForward
