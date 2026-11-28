#include "graphics/host_gpu/renderer/pipeline/lookahead.h"
#include "graphics/host_gpu/renderer/pipeline/lookaheadFaults.h"
#include "graphics/host_gpu/pageGenerations.h"

#include "common/perfSummary.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <xxhash.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <pthread.h>
#include <sys/resource.h>
#endif

namespace Libs::Graphics {

namespace IR = ShaderRecompiler::IR;
using Common::PerfSummary::Add;
using Common::PerfSummary::Counter;

namespace {

// Logs what the walk reads through its memory callback. A read that fails fails the walk ahead:
// the command thread cannot check a failed read.
struct LoggedReader {
	Lookahead::Hooks hooks;
	GuestReadLog*    log    = nullptr;
	bool             failed = false;

	static bool Read(void* user, uint64_t address, std::span<uint32_t> values) {
		auto& self = *static_cast<LoggedReader*>(user);
		if (values.empty()) return false;
		if (!self.hooks.read(address, values.data(), values.size_bytes())) {
			self.failed = true;
			return false;
		}
		self.log->AddRange(address, values);
		Add(Counter::LaResolveBytes, values.size_bytes());
		return true;
	}
};

// The image heap belongs to the command thread. A walk ahead assumes the view the command thread
// got last for the same request; the command thread repeats the acquisition and compares before
// it uses the walk. A request it never acquired gives the walk up (declining would change what
// the walk produces).
struct PredictingImageHeap final: IR::ImageHeapSource {
	using Predict = bool (*)(const void* self, const IR::ImageHeapRequest&, Lookahead::HeapUse&);
	const void*              owner   = nullptr;
	Predict                  predict = nullptr;
	Lookahead::Resolution*   out     = nullptr;
	bool                     unknown = false;
	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& view) override {
		Lookahead::HeapUse use;
		if (!predict(owner, request, use)) {
			unknown = true;
			return false;
		}
		auto& kept      = out->heap.emplace_back(std::move(use));
		kept.request    = request;
		view.slots      = kept.slots;
		view.slot_count = kept.slot_count;
		view.kinds      = kept.kinds;
		return true;
	}
};

// Heap rows the GPU reported so far; the command thread acquires them again and compares. Rejects
// are logged by the command thread when it uses the walk.
struct PeekingHeapRows final: IR::HeapRowSource {
	Lookahead::PeekRows    peek    = nullptr;
	void*                  context = nullptr;
	Lookahead::Resolution* out     = nullptr;
	bool                   unknown = false;
	bool Acquire(uint64_t shader, uint32_t source, uint64_t count, IR::HeapRowView& view) override {
		if (peek == nullptr || !peek(context, shader, source, count, view)) {
			unknown = true;
			return false;
		}
		out->rows.push_back({.shader = shader, .source = source, .count = count,
		                     .first = view.first, .rows = view.rows});
		return view.first != UINT32_MAX;
	}
	void Reject(uint64_t shader, uint32_t source, uint32_t row, const IR::DescriptorValue& value,
	            std::string_view reason) override {
		out->rejects.push_back({.shader = shader, .source = source, .row = row, .value = value,
		                        .reason = std::string(reason)});
	}
};

uint32_t EnvNumber(const char* name, uint32_t fallback, uint32_t low, uint32_t high) {
	const char* value = std::getenv(name);
	if (value == nullptr || value[0] == 0) return fallback;
	const auto parsed = std::strtoul(value, nullptr, 10);
	return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, low, high));
}

// How long the command thread waits for a helper that is resolving its inputs right now.
uint32_t WaitMicros() {
	static const uint32_t micros = EnvNumber("KYTY_LOOKAHEAD_WAIT_US", 100u, 0u, 5000u);
	return micros;
}

// A program whose walks ahead fail this often, and never succeed, is not walked ahead again.
constexpr uint32_t MaxFailuresWithoutSuccess = 8;
// A program whose walks ahead fault this often is not walked ahead again (toggle
// lookahead_fault_skip=0 keeps walking them).
constexpr uint32_t MaxFaultingResolves = 2;

template <typename T>
bool SameVectors(const std::vector<T>& a, const std::vector<T>& b) {
	return a == b;
}

} // namespace

bool LookaheadJob::Matches(const void* other_program, const IR::SrtRuntime& runtime) const {
	return program == other_program && shader_base == runtime.shader_base &&
	       indirect_args_address == runtime.indirect_args_address &&
	       std::ranges::equal(UserData(), runtime.user_data) &&
	       std::ranges::equal(WorkgroupCounts(), runtime.workgroup_counts);
}

Lookahead::Mode Lookahead::EnvMode() {
	const char* value = std::getenv("KYTY_LOOKAHEAD");
	if (value == nullptr) return Mode::Off;
	if (std::strcmp(value, "1") == 0) return Mode::On;
	if (std::strcmp(value, "verify") == 0) return Mode::Verify;
	return Mode::Off;
}

uint32_t WindowJobs() {
	static const uint32_t jobs = EnvNumber("KYTY_LOOKAHEAD_WINDOW", 6000u, 0u, 1u << 20u);
	return jobs;
}

uint32_t Lookahead::EnvHelpers() {
	return EnvNumber("KYTY_LOOKAHEAD_HELPERS", 4u, 1u, 16u);
}

Lookahead::Lookahead(Mode mode, Hooks hooks, bool thread, uint32_t helpers):
    m_mode(mode), m_hooks(hooks) {
	if (mode != Mode::Off && EnvNumber("KYTY_LOOKAHEAD_GENERATIONS", 1u, 0u, 1u) != 0) {
		PageGenerations::Global().Enable();
		m_generations_enabled = true;
		m_generations.store(true, std::memory_order_relaxed);
	}
	if (thread && mode != Mode::Off) {
		const auto count = helpers != 0 ? helpers : EnvHelpers();
		for (uint32_t index = 0; index < count; ++index) {
			m_helpers.push_back(std::make_unique<Helper>());
		}
		for (uint32_t index = 0; index < count; ++index) {
			m_threads.emplace_back([this, index](const std::stop_token& stop) { Run(stop, index); });
		}
	}
}

Lookahead::~Lookahead() {
	for (auto& thread: m_threads) thread.request_stop();
	{
		std::scoped_lock lock(m_queue_mutex);
	}
	m_queue_ready.notify_all();
	for (auto& thread: m_threads) {
		if (thread.joinable()) thread.join();
	}
}

void Lookahead::BeginSubmission(uint64_t serial) {
	std::scoped_lock lock(m_queue_mutex);
	if (m_submissions.size() >= 4096) m_submissions.pop_front();
	m_submissions.emplace_back(serial, m_sequence.load(std::memory_order_relaxed) + 1);
}

void Lookahead::Executing(uint64_t serial) {
	if (serial == 0) {
		// A submission fed by the parse thread: its jobs are paced by the feed.
		if (m_position.exchange(0, std::memory_order_relaxed) != 0) m_queue_ready.notify_all();
		return;
	}
	{
		std::scoped_lock lock(m_queue_mutex);
		const auto found = std::ranges::lower_bound(
		    m_submissions, serial, {}, [](const auto& entry) { return entry.first; });
		if (found == m_submissions.end() || found->first != serial) return;
		const auto first = found->second;
		if (first <= m_position.load(std::memory_order_relaxed)) return;
		m_position.store(first, std::memory_order_relaxed);
		m_submissions.erase(m_submissions.begin(), found);
	}
	m_queue_ready.notify_all();
}

void Lookahead::SetFaultSkip(bool skip) {
	if (m_fault_skip.exchange(skip, std::memory_order_relaxed) == skip || skip) return;
	// Off: programs skipped for faulting are walked ahead again (helpers read this flag; the
	// skip sets are theirs, so they clear them themselves).
	m_fault_skip_epoch.fetch_add(1, std::memory_order_relaxed);
}

void Lookahead::SetHelperLimit(uint32_t limit) {
	const auto count = static_cast<uint32_t>(m_helpers.size());
	m_helper_limit.store(limit == 0 ? count : std::min(limit, count), std::memory_order_relaxed);
	m_queue_ready.notify_all();
}

void Lookahead::SetRowPeek(PeekRows peek, void* context) {
	m_peek_context.store(context, std::memory_order_relaxed);
	m_peek_rows.store(peek, std::memory_order_release);
}

void Lookahead::SetImageHeapPresent(bool present) {
	m_image_heap_present.store(present, std::memory_order_release);
}

size_t Lookahead::HeapKeyHash::operator()(const HeapKey& key) const noexcept {
	const std::array<uint64_t, 6> words {key.base, key.size, key.step, key.first, key.count,
	                                     reinterpret_cast<uint64_t>(key.root)};
	return static_cast<size_t>(XXH3_64bits(words.data(), sizeof(words)));
}

Lookahead::HeapKey Lookahead::MakeHeapKey(const IR::ImageHeapRequest& request) {
	return {.base  = request.base,
	        .size  = request.size,
	        .step  = request.step,
	        .first = request.first,
	        .count = request.count,
	        .root  = request.root};
}

void Lookahead::NoteHeapView(const IR::ImageHeapRequest& request, const IR::ImageHeapView& view) {
	const auto key  = MakeHeapKey(request);
	const auto same = [&](const HeapUse& use) {
		return use.slots == view.slots && use.slot_count == view.slot_count &&
		       std::ranges::equal(use.kinds, view.kinds);
	};
	{
		std::shared_lock lock(m_heap_mutex);
		const auto found = m_heap_views.find(key);
		if (found != m_heap_views.end() && same(found->second)) return;
	}
	std::unique_lock lock(m_heap_mutex);
	if (m_heap_views.size() >= 65536) m_heap_views.clear();
	auto& use      = m_heap_views[key];
	use.request    = request;
	use.slots      = view.slots;
	use.slot_count = view.slot_count;
	use.kinds.assign(view.kinds.begin(), view.kinds.end());
}

bool Lookahead::PredictHeap(const IR::ImageHeapRequest& request, HeapUse& use) const {
	std::shared_lock lock(m_heap_mutex);
	const auto found = m_heap_views.find(MakeHeapKey(request));
	if (found == m_heap_views.end()) return false;
	use = found->second;
	return true;
}

void Lookahead::SetActive(bool active) {
	if (m_active.exchange(active, std::memory_order_relaxed) == active || active) return;
	size_t dropped = 0;
	{
		std::scoped_lock lock(m_queue_mutex);
		dropped += m_queue.size();
		m_queue.clear();
		std::erase_if(m_pending, [](auto& entry) {
			entry.second.queued = 0;
			entry.second.cancel = 0;
			return entry.second.running == 0;
		});
	}
	{
		std::scoped_lock lock(m_table_mutex);
		dropped += m_resolved_count;
		m_table.clear();
		m_order.clear();
		m_resolved_count = 0;
	}
	m_dropped += dropped;
	Add(Counter::LaDropped, dropped);
}

uint64_t Lookahead::Fingerprint(const void* program, uint64_t shader_base, uint64_t indirect_args,
                                std::span<const uint32_t> workgroup_counts,
                                std::span<const uint32_t> user_data) {
	std::array<uint32_t, 8 + 3 + 40> words {};
	const auto put = [&](size_t at, uint64_t value) {
		words[at]      = static_cast<uint32_t>(value);
		words[at + 1u] = static_cast<uint32_t>(value >> 32u);
	};
	put(0, reinterpret_cast<uint64_t>(program));
	put(2, shader_base);
	put(4, indirect_args);
	const auto counts = workgroup_counts.first(std::min<size_t>(workgroup_counts.size(), 3u));
	const auto data   = user_data.first(std::min<size_t>(user_data.size(), 40u));
	words[6] = static_cast<uint32_t>(counts.size());
	words[7] = static_cast<uint32_t>(data.size());
	std::ranges::copy(counts, words.begin() + 8);
	std::ranges::copy(data, words.begin() + 11);
	return XXH3_64bits(words.data(), (11u + data.size()) * sizeof(uint32_t));
}

void Lookahead::Enqueue(LookaheadJob&& job) {
	if (!Active() || job.plan == nullptr) return;
	job.sequence    = m_sequence.fetch_add(1, std::memory_order_relaxed) + 1;
	job.fingerprint = Fingerprint(job.program, job.shader_base, job.indirect_args_address,
	                              job.WorkgroupCounts(), job.UserData());
	size_t dropped = 0;
	{
		// Full: the newest job goes (the oldest are the ones the command thread needs next).
		std::scoped_lock lock(m_queue_mutex);
		m_program_jobs[job.program] = job;
		if (m_queue.size() >= MaxQueued) {
			dropped++;
		} else {
			m_pending[job.fingerprint].queued++;
			m_queue.push_back(std::move(job));
		}
	}
	m_queued++;
	Add(Counter::LaJobs);
	if (dropped != 0) {
		m_dropped += dropped;
		Add(Counter::LaDropped, dropped);
	}
	m_queue_ready.notify_one();
}

bool Lookahead::PopJob(LookaheadJob& job, bool windowed) {
	while (!m_queue.empty()) {
		const auto position = m_position.load(std::memory_order_relaxed);
		if (windowed && position != 0 && WindowJobs() != 0 &&
		    m_queue.front().sequence > position + WindowJobs()) {
			return false; // Too far ahead of execution: its bytes may still change.
		}
		job = std::move(m_queue.front());
		m_queue.pop_front();
		const auto found = m_pending.find(job.fingerprint);
		if (found == m_pending.end()) continue; // Dropped by SetActive meanwhile.
		auto& pending = found->second;
		if (pending.queued > 0) pending.queued--;
		if (pending.cancel > 0) {
			// The command thread passed a job of these inputs: the oldest one is it.
			pending.cancel--;
			if (pending.queued == 0 && pending.running == 0) m_pending.erase(found);
			Add(Counter::LaCancelled);
			continue;
		}
		pending.running++;
		return true;
	}
	return false;
}

void Lookahead::FinishJob(uint64_t fingerprint) {
	{
		std::scoped_lock lock(m_queue_mutex);
		const auto found = m_pending.find(fingerprint);
		if (found != m_pending.end()) {
			auto& pending = found->second;
			if (pending.running > 0) pending.running--;
			if (pending.queued == 0 && pending.running == 0 && pending.cancel == 0) {
				m_pending.erase(found);
			}
		}
	}
	m_job_done.notify_all();
}

Lookahead::Result Lookahead::Resolve(Helper& helper, const LookaheadJob& job, Resolution& out) {
	auto& slot = helper.scratch[job.plan];
	if (slot == nullptr) {
		if (helper.scratch.size() > 4096) {
			helper.scratch.clear();
			return Resolve(helper, job, out);
		}
		slot = std::make_unique<IR::WalkScratch>();
	}
	auto& scratch = *slot;
	scratch.Prepare(*job.plan);
	scratch.loads.clear();
	out.job = job;
	out.log.Clear();
	out.heap.clear();
	out.rows.clear();
	out.rejects.clear();
	out.pages.clear();
	out.generation_epoch = 0;
	auto&      generations = PageGenerations::Global();
	const bool vouch       = m_generations.load(std::memory_order_relaxed);
	const auto epoch       = vouch ? generations.Epoch() : 0; // Before any byte is read.
	LoggedReader        reader {.hooks = m_hooks, .log = &out.log};
	PredictingImageHeap heap;
	heap.owner   = this;
	heap.predict = [](const void* self, const IR::ImageHeapRequest& request, HeapUse& use) {
		return static_cast<const Lookahead*>(self)->PredictHeap(request, use);
	};
	heap.out = &out;
	PeekingHeapRows rows;
	rows.peek    = m_peek_rows.load(std::memory_order_acquire);
	rows.context = m_peek_context.load(std::memory_order_relaxed);
	rows.out     = &out;
	const IR::SrtRuntime runtime {
	    .user_data                  = job.UserData(),
	    .shader_base                = job.shader_base,
	    .userdata                   = &reader,
	    .read_specialization_memory = &LoggedReader::Read,
	    .workgroup_counts           = job.WorkgroupCounts(),
	    .indirect_args_address      = job.indirect_args_address,
	    .image_heap = m_image_heap_present.load(std::memory_order_acquire) ? &heap : nullptr,
	    .heap_rows  = rows.peek != nullptr ? &rows : nullptr,
	};
	bool ok = false;
	{
		IR::ScopedWalkScratch scoped(scratch);
		ok = IR::MaterializeResources(*job.plan, runtime, out.resources, out.specialization);
	}
	if (heap.unknown || rows.unknown) return Result::Heap;
	if (!ok || reader.failed) return Result::Failed;
	out.log.AddLoads(scratch.loads);
	if (!out.log.Finish()) return Result::Failed;
	if (vouch) {
		out.log.Pages(out.pages);
		if (generations.Stable(out.pages, epoch)) out.generation_epoch = epoch;
	}
	return Result::Ok;
}

// Which input of the program's newest job differs from what the command thread walks with: the
// scan that queues jobs sees other registers than execution (counters, and the first cases logged).
void Lookahead::NoteInputDifference(const LookaheadJob& job, const IR::SrtRuntime& runtime) {
	const bool base   = job.shader_base != runtime.shader_base;
	const bool args   = job.indirect_args_address != runtime.indirect_args_address;
	const bool counts = !std::ranges::equal(job.WorkgroupCounts(), runtime.workgroup_counts);
	uint32_t   words  = 0, first_word = UINT32_MAX;
	if (job.user_data_count != runtime.user_data.size()) {
		words = UINT32_MAX;
	} else {
		for (uint32_t i = 0; i < job.user_data_count; ++i) {
			if (job.user_data[i] != runtime.user_data[i]) {
				words++;
				if (first_word == UINT32_MAX) first_word = i;
			}
		}
	}
	if (base) Add(Counter::LaDiffBase);
	if (args) Add(Counter::LaDiffArgs);
	if (counts) Add(Counter::LaDiffCounts);
	if (words != 0) Add(Counter::LaDiffUserData);
	if (!base && !args && !counts && words == 0) {
		// The same inputs as its newest job: that job was used by an earlier op or dropped.
		Add(Counter::LaDiffNone);
		return;
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) >= 48) return;
	std::fprintf(stderr,
	             "[lookahead] inputs differ: shader %016" PRIx64 " base %d args %d counts %d (job %u,%u,%u"
	             " run %u,%u,%u) user data words %u/%u first %u: job %08x run %08x\n",
	             job.plan != nullptr ? job.plan->shader_hash : 0, base, args, counts,
	             job.workgroup_counts[0], job.workgroup_counts[1], job.workgroup_counts[2],
	             runtime.workgroup_counts.size() > 0 ? runtime.workgroup_counts[0] : 0u,
	             runtime.workgroup_counts.size() > 1 ? runtime.workgroup_counts[1] : 0u,
	             runtime.workgroup_counts.size() > 2 ? runtime.workgroup_counts[2] : 0u, words,
	             job.user_data_count, first_word,
	             first_word < job.user_data_count ? job.user_data[first_word] : 0u,
	             first_word < runtime.user_data.size() ? runtime.user_data[first_word] : 0u);
}

bool Lookahead::Stale(uint64_t sequence) const {
	return sequence + MaxLag < m_used_sequence.load(std::memory_order_relaxed) ||
	       sequence + PassedMargin < m_position.load(std::memory_order_relaxed) ||
	       sequence + MaxAge < m_sequence.load(std::memory_order_relaxed);
}

// Which input of the program's newest job differs from what the command thread walks with: the
// scan that queues jobs sees other registers than execution (counters, and the first cases logged).
void Lookahead::NoteInputDifference(const LookaheadJob& job, const IR::SrtRuntime& runtime) {
	const bool base   = job.shader_base != runtime.shader_base;
	const bool args   = job.indirect_args_address != runtime.indirect_args_address;
	const bool counts = !std::ranges::equal(job.WorkgroupCounts(), runtime.workgroup_counts);
	uint32_t   words  = 0, first_word = UINT32_MAX;
	if (job.user_data_count != runtime.user_data.size()) {
		words = UINT32_MAX;
	} else {
		for (uint32_t i = 0; i < job.user_data_count; ++i) {
			if (job.user_data[i] != runtime.user_data[i]) {
				words++;
				if (first_word == UINT32_MAX) first_word = i;
			}
		}
	}
	if (base) Add(Counter::LaDiffBase);
	if (args) Add(Counter::LaDiffArgs);
	if (counts) Add(Counter::LaDiffCounts);
	if (words != 0) Add(Counter::LaDiffUserData);
	if (!base && !args && !counts && words == 0) {
		// The same inputs as its newest job: that job was used by an earlier op or dropped.
		Add(Counter::LaDiffNone);
		return;
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) >= 48) return;
	std::fprintf(stderr,
	             "[lookahead] inputs differ: shader %016" PRIx64 " base %d args %d counts %d (job %u,%u,%u"
	             " run %u,%u,%u) user data words %u/%u first %u: job %08x run %08x\n",
	             job.plan != nullptr ? job.plan->shader_hash : 0, base, args, counts,
	             job.workgroup_counts[0], job.workgroup_counts[1], job.workgroup_counts[2],
	             runtime.workgroup_counts.size() > 0 ? runtime.workgroup_counts[0] : 0u,
	             runtime.workgroup_counts.size() > 1 ? runtime.workgroup_counts[1] : 0u,
	             runtime.workgroup_counts.size() > 2 ? runtime.workgroup_counts[2] : 0u, words,
	             job.user_data_count, first_word,
	             first_word < job.user_data_count ? job.user_data[first_word] : 0u,
	             first_word < runtime.user_data.size() ? runtime.user_data[first_word] : 0u);
}

bool Lookahead::Stale(uint64_t sequence) const {
	return sequence + MaxLag < m_used_sequence.load(std::memory_order_relaxed) ||
	       sequence + PassedMargin < m_position.load(std::memory_order_relaxed) ||
	       sequence + MaxAge < m_sequence.load(std::memory_order_relaxed);
}

size_t Lookahead::PurgePassed() {
	size_t dropped = 0;
	// Passed or too old, or (full) the oldest: resolutions nobody takes must not block the helpers.
	while (!m_order.empty() &&
	       (Stale(m_order.front().second) || m_resolved_count >= MaxResolved)) {
		const auto [fingerprint, sequence] = m_order.front();
		m_order.pop_front();
		const auto found = m_table.find(fingerprint);
		if (found == m_table.end()) continue;
		auto&      list = found->second;
		const auto it   = std::ranges::find_if(
            list, [&](const auto& entry) { return entry->job.sequence == sequence; });
		if (it == list.end()) continue;
		list.erase(it);
		if (list.empty()) m_table.erase(found);
		m_resolved_count--;
		dropped++;
	}
	return dropped;
}

void Lookahead::Store(std::unique_ptr<Resolution> resolution, const std::stop_token* stop) {
	const auto fingerprint = resolution->job.fingerprint;
	const auto sequence    = resolution->job.sequence;
	size_t     dropped     = 0;
	{
		std::unique_lock lock(m_table_mutex);
		dropped += PurgePassed();
		(void)stop;
		if (resolution != nullptr) {
			// Oldest first: helpers finish out of order.
			auto&      list = m_table[fingerprint];
			const auto at   = std::ranges::find_if(list, [&](const auto& entry) {
                return entry->job.sequence > sequence;
            });
			list.insert(at, std::move(resolution));
			m_order.emplace_back(fingerprint, sequence);
			m_resolved_count++;
		}
	}
	if (dropped != 0) {
		m_dropped += dropped;
		Add(Counter::LaDropped, dropped);
	}
}

void Lookahead::ResolveOne(Helper& helper, LookaheadJob&& job, const std::stop_token* stop) {
	const auto fingerprint = job.fingerprint;
	if (const auto epoch = m_fault_skip_epoch.load(std::memory_order_relaxed);
	    epoch != helper.fault_skip_epoch) {
		helper.fault_skip_epoch = epoch;
		helper.skipped.clear();
		for (auto& [program, state]: helper.programs) state.faulting = 0;
	}
	if (Stale(job.sequence) || helper.skipped.contains(job.program)) {
		m_dropped++;
		Add(Counter::LaDropped);
		FinishJob(fingerprint);
		return;
	}
	auto resolution = std::make_unique<Resolution>();
	const auto start  = std::chrono::steady_clock::now();
	const auto faults = t_lookahead_faults;
	const auto result = Resolve(helper, job, *resolution);
	if (t_lookahead_faults != faults) {
		// Its walker loads fault (protected or unmapped pages): each costs a signal and contends
		// with the command thread's page protection changes. Such programs are walked inline.
		auto& faulty = helper.programs[job.program].faulting;
		if (++faulty >= MaxFaultingResolves && m_fault_skip.load(std::memory_order_relaxed)) {
			helper.skipped.insert(job.program);
			Add(Counter::LaSkippedFaulting);
		}
	}
	Add(Counter::LaResolveUs,
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
	                              std::chrono::steady_clock::now() - start)
	                              .count()));
	auto& state = helper.programs[job.program];
	if (result != Result::Ok) {
		(result == Result::Heap ? m_heap : m_failed)++;
		Add(result == Result::Heap ? Counter::LaResolveHeap : Counter::LaResolveFails);
		// A heap view the command thread has not acquired yet is no reason to give up.
		if (result == Result::Failed && ++state.failures >= MaxFailuresWithoutSuccess &&
		    state.successes == 0) {
			helper.skipped.insert(job.program);
		}
		FinishJob(fingerprint);
		return;
	}
	state.successes++;
	m_resolved++;
	Add(Counter::LaResolved);
	if (Active()) Store(std::move(resolution), stop);
	FinishJob(fingerprint);
}

void Lookahead::ResolvePending() {
	const bool speculative = IR::SrtSpeculativeThread();
	IR::SetSrtSpeculativeThread(true);
	for (;;) {
		LookaheadJob job;
		{
			std::scoped_lock lock(m_queue_mutex);
			if (!PopJob(job)) break;
		}
		ResolveOne(m_inline_helper, std::move(job), nullptr);
	}
	IR::SetSrtSpeculativeThread(speculative);
}

void Lookahead::Run(const std::stop_token& stop, uint32_t index) {
#if defined(__linux__)
	char name[16];
	std::snprintf(name, sizeof(name), "kyty_la%u", index);
	pthread_setname_np(pthread_self(), name);
#endif
	IR::SetSrtSpeculativeThread(true);
	auto& helper = *m_helpers[index];
	for (;;) {
		LookaheadJob job;
		{
			std::unique_lock lock(m_queue_mutex);
			for (;;) {
				if (stop.stop_requested()) return;
				// Toggle lookahead_one=1: only the first helper resolves (A/B of helper count).
				if (index < m_helper_limit.load(std::memory_order_relaxed) && PopJob(job, true)) break;
				// Woken by new jobs and by execution moving on; the timeout covers a window
				// opened by neither (a submission the scan did not register).
				m_queue_ready.wait_for(lock, std::chrono::milliseconds(2));
			}
		}
#if defined(__linux__)
		// Page faults the helper takes while resolving (KYTY_LOOKAHEAD stats).
		rusage before {};
		getrusage(RUSAGE_THREAD, &before);
#endif
		ResolveOne(helper, std::move(job), &stop);
#if defined(__linux__)
		rusage after {};
		getrusage(RUSAGE_THREAD, &after);
		Add(Counter::LaHelperMinorFaults, static_cast<uint64_t>(after.ru_minflt - before.ru_minflt));
		Add(Counter::LaHelperMajorFaults, static_cast<uint64_t>(after.ru_majflt - before.ru_majflt));
		Add(Counter::LaHelperSwitches, static_cast<uint64_t>(after.ru_nivcsw - before.ru_nivcsw));
#endif
	}
}

std::unique_ptr<Lookahead::Resolution> Lookahead::FindResolution(uint64_t fingerprint,
                                                                 const void* program,
                                                                 const IR::SrtRuntime& runtime) {
	std::unique_ptr<Resolution> resolution;
	{
		std::scoped_lock lock(m_table_mutex);
		const auto found = m_table.find(fingerprint);
		if (found == m_table.end()) return nullptr;
		auto& list = found->second;
		const auto it = std::ranges::find_if(
		    list, [&](const auto& entry) { return entry->job.Matches(program, runtime); });
		if (it == list.end()) return nullptr;
		resolution = std::move(*it);
		list.erase(it);
		if (list.empty()) m_table.erase(found);
		m_resolved_count--;
	}
	return resolution;
}

bool Lookahead::ReplayHeap(const Resolution& resolution, const IR::SrtRuntime& runtime) {
	for (const auto& use: resolution.heap) {
		IR::ImageHeapView view;
		if (runtime.image_heap == nullptr || !runtime.image_heap->Acquire(use.request, view)) {
			return false;
		}
		if (view.slots != use.slots || view.slot_count != use.slot_count ||
		    !std::ranges::equal(view.kinds, use.kinds)) {
			NoteHeapView(use.request, view);
			return false;
		}
	}
	for (const auto& use: resolution.rows) {
		IR::HeapRowView view;
		if (runtime.heap_rows == nullptr) return false;
		runtime.heap_rows->Acquire(use.shader, use.source, use.count, view);
		if (view.first != use.first || view.rows != use.rows) return false;
	}
	for (const auto& reject: resolution.rejects) {
		runtime.heap_rows->Reject(reject.shader, reject.source, reject.row, reject.value,
		                          reject.reason);
	}
	return true;
}

std::unique_ptr<Lookahead::Resolution> Lookahead::Take(const void* program,
                                                       const IR::SrtRuntime& runtime,
                                                       Outcome& outcome) {
	outcome = Outcome::MissNone;
	const auto fingerprint = Fingerprint(program, runtime.shader_base, runtime.indirect_args_address,
	                                     runtime.workgroup_counts, runtime.user_data);
	struct Memory final: GuestReadLog::Memory {
		const Hooks& hooks;
		explicit Memory(const Hooks& h): hooks(h) {}
		const void* View(uint64_t address, uint64_t size) override {
			return hooks.view != nullptr ? hooks.view(address, size) : nullptr;
		}
		bool Read(uint64_t address, void* data, uint64_t size) override {
			return hooks.read(address, data, size);
		}
		bool GpuOwned(uint64_t address, uint64_t size) override {
			return hooks.gpu_owned != nullptr && hooks.gpu_owned(address, size);
		}
	} memory(m_hooks);
	bool waited = false;
	for (;;) {
		// Oldest first; a resolution that no longer holds makes way for a newer one of the same
		// inputs (it read the memory later).
		while (auto resolution = FindResolution(fingerprint, program, runtime)) {
			uint64_t bytes = 0;
			auto     check = GuestReadLog::Check::Changed;
			bool     vouched = false;
			if (resolution->generation_epoch != 0 && m_generations.load(std::memory_order_relaxed)) {
				vouched = !PageGenerations::Global().ChangedSince(resolution->pages,
				                                                  resolution->generation_epoch);
				Add(vouched ? Counter::LaGenUnchanged : Counter::LaGenChanged);
			} else {
				Add(Counter::LaGenNone);
			}
			if (vouched && !m_generations_verify.load(std::memory_order_relaxed)) {
				check = GuestReadLog::Check::Valid;
			} else {
				check = resolution->log.StillValid(memory, bytes);
				Add(Counter::LaRevalidateBytes, bytes);
				if (vouched) {
					Add(Counter::LaGenVerified);
					if (check != GuestReadLog::Check::Valid) Add(Counter::LaGenWrong);
				}
			}
			switch (check) {
				case GuestReadLog::Check::Valid:
					if (!ReplayHeap(*resolution, runtime)) {
						outcome = Outcome::MissHeap;
						continue;
					}
					{
						auto used = m_used_sequence.load(std::memory_order_relaxed);
						while (used < resolution->job.sequence &&
						       !m_used_sequence.compare_exchange_weak(used, resolution->job.sequence,
						                                              std::memory_order_relaxed)) {
						}
					}
					if (!resolution->heap.empty() || !resolution->rows.empty()) {
						Add(Counter::LaHeapUses);
					}
					outcome = Outcome::Hit;
					return resolution;
				case GuestReadLog::Check::Changed: outcome = Outcome::MissChanged; break;
				case GuestReadLog::Check::GpuOwned: outcome = Outcome::MissGpu; break;
				case GuestReadLog::Check::Unreadable: outcome = Outcome::MissUnread; break;
			}
		}
		if (outcome != Outcome::MissNone) return nullptr;
		// None stored: a helper may be on it right now, or it is still queued.
		std::unique_lock lock(m_queue_mutex);
		const auto found = m_pending.find(fingerprint);
		if (found == m_pending.end()) {
			const auto job = m_program_jobs.find(program);
			if (job != m_program_jobs.end() &&
			    job->second.sequence + RecentJobs > m_sequence.load(std::memory_order_relaxed)) {
				outcome = Outcome::MissInputs;
				NoteInputDifference(job->second, runtime);
			}
			return nullptr;
		}
		auto& pending = found->second;
		if (pending.running > 0 && !waited && WaitMicros() != 0) {
			waited           = true;
			const auto start = std::chrono::steady_clock::now();
			m_job_done.wait_for(lock, std::chrono::microseconds(WaitMicros()), [&] {
				const auto now = m_pending.find(fingerprint);
				return now == m_pending.end() || now->second.running == 0;
			});
			Add(Counter::LaWaits);
			Add(Counter::LaWaitUs,
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
			                              std::chrono::steady_clock::now() - start)
			                              .count()));
			continue;
		}
		// Queued, not started: the helpers skip the oldest job of these inputs (this one).
		const auto again = m_pending.find(fingerprint);
		if (again != m_pending.end() && again->second.queued > again->second.cancel) {
			again->second.cancel++;
		}
		outcome = Outcome::MissPending;
		return nullptr;
	}
}

bool Lookahead::SameResult(const IR::ResourceSnapshot&       a_resources,
                           const IR::ResourceSpecialization& a_specialization,
                           const IR::ResourceSnapshot&       b_resources,
                           const IR::ResourceSpecialization& b_specialization) {
	return SameVectors(a_resources.buffers, b_resources.buffers) &&
	       SameVectors(a_resources.images, b_resources.images) &&
	       SameVectors(a_resources.samplers, b_resources.samplers) &&
	       SameVectors(a_resources.flattened_srt, b_resources.flattened_srt) &&
	       SameVectors(a_resources.user_data, b_resources.user_data) &&
	       SameVectors(a_resources.specialization_reads, b_resources.specialization_reads) &&
	       a_resources.uniform_fill == b_resources.uniform_fill &&
	       a_specialization == b_specialization;
}

Lookahead::Stats Lookahead::GetStats() const {
	return {m_queued.load(), m_resolved.load(), m_failed.load(), m_heap.load(), m_dropped.load()};
}

} // namespace Libs::Graphics
