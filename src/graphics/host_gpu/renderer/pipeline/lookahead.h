#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_LOOKAHEAD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_LOOKAHEAD_H_

#include "graphics/host_gpu/renderer/pipeline/guestReadLog.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>
#include <stop_token>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics {

// The inputs of one program's resource walk (MaterializeResources) at one draw or dispatch, as a
// scan of the submitted commands sees them before the command thread runs them.
struct LookaheadJob {
	const void*                               program = nullptr; // What the command thread matches.
	const ShaderRecompiler::IR::ResourcePlan* plan    = nullptr;
	uint64_t                                  shader_base           = 0;
	uint64_t                                  indirect_args_address = 0;
	std::array<uint32_t, 40>                  user_data {};
	uint32_t                                  user_data_count       = 0;
	std::array<uint32_t, 3>                   workgroup_counts {};
	uint32_t                                  workgroup_count_size  = 0; // 0 or 3, as SrtRuntime has.
	uint64_t                                  sequence              = 0;
	uint64_t                                  fingerprint           = 0;

	[[nodiscard]] std::span<const uint32_t> UserData() const {
		return std::span(user_data).first(user_data_count);
	}
	[[nodiscard]] std::span<const uint32_t> WorkgroupCounts() const {
		return std::span(workgroup_counts).first(workgroup_count_size);
	}
	[[nodiscard]] bool Matches(const void* other_program,
	                           const ShaderRecompiler::IR::SrtRuntime& runtime) const;
};

// Resource walks of draws and dispatches resolved ahead of the command thread (KYTY_LOOKAHEAD).
// Helper threads (KYTY_LOOKAHEAD_HELPERS, default 4) take jobs in submission order, walk each
// program's plan with scratch of their own and log every guest read (GuestReadLog). The command
// thread takes the resolution whose inputs equal its own and uses it only if every logged read
// still holds and the GPU owns none of the bytes; otherwise it walks itself, as without lookahead.
// The walk ahead reads the backing store and never reads back GPU-written memory or handles
// faults.
//
// The image heap and the GPU's heap-row reports are command-thread state. A walk ahead that needs
// them assumes the view the command thread got last for the same request (image heap) or the rows
// reported so far (heap rows); the command thread repeats those acquisitions, in order, before it
// uses the resolution and uses it only if every view is the same (as MaterializationMemo replays
// a memoized walk's heap acquisitions).
//
// Design after TheCruZ's KytyEmu resolve thread and resolve helper (11d077ed, 7e31e056: program
// lock, plan scratch and the reads of GPU-written memory are the races to handle); this is a new,
// smaller implementation that leaves the command processor as it is.
class Lookahead {
public:
	enum class Mode : uint8_t { Off, On, Verify };
	// KYTY_LOOKAHEAD=1 (on) or =verify; anything else is off.
	static Mode EnvMode();
	// KYTY_LOOKAHEAD_HELPERS (1-16, default 4).
	static uint32_t EnvHelpers();

	struct Hooks {
		bool (*read)(uint64_t address, void* data, uint64_t size)   = nullptr; // Any thread.
		const void* (*view)(uint64_t address, uint64_t size)        = nullptr; // Command thread.
		bool (*gpu_owned)(uint64_t address, uint64_t size)          = nullptr; // Command thread.
	};

	// Heap rows as reported so far, without registering the root (any thread). False when the
	// root has never been acquired by the command thread.
	using PeekRows = bool (*)(void* context, uint64_t shader, uint32_t source, uint64_t count,
	                          ShaderRecompiler::IR::HeapRowView& view);

	struct HeapUse {
		ShaderRecompiler::IR::ImageHeapRequest             request;
		uint64_t                                           slots      = 0;
		uint32_t                                           slot_count = 0;
		std::vector<ShaderRecompiler::IR::DescriptorValue> kinds;
	};
	struct RowUse {
		uint64_t              shader = 0;
		uint32_t              source = 0;
		uint64_t              count  = 0;
		uint32_t              first  = UINT32_MAX;
		std::vector<uint32_t> rows;
	};
	struct RowReject {
		uint64_t                              shader = 0;
		uint32_t                              source = 0;
		uint32_t                              row    = 0;
		ShaderRecompiler::IR::DescriptorValue value;
		std::string                           reason;
	};

	struct Resolution {
		LookaheadJob                                 job;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		GuestReadLog                                 log;
		std::deque<HeapUse>                          heap; // In the order the walk acquired them.
		std::vector<RowUse>                          rows;
		std::vector<RowReject>                       rejects;
		// PageGenerations: the pages of every logged read and the epoch they were stable at
		// (generation_epoch 0: not vouched for, the bytes are compared).
		std::vector<uint64_t>                        pages;
		uint64_t                                     generation_epoch = 0;
	};

	enum class Outcome : uint8_t {
		Hit,
		MissNone,
		MissChanged,
		MissGpu,
		MissUnread,
		MissHeap,
		MissPending,
		MissInputs
	};

	// Without `thread` nothing resolves until ResolvePending() (tests). helpers 0 = EnvHelpers().
	Lookahead(Mode mode, Hooks hooks, bool thread = true, uint32_t helpers = 0);
	~Lookahead();
	Lookahead(const Lookahead&)            = delete;
	Lookahead& operator=(const Lookahead&) = delete;

	[[nodiscard]] Mode GetMode() const { return m_mode; }
	// Verify hits (env verify, or the toggle lookahead_verify=1).
	[[nodiscard]] bool Verifying() const {
		return m_mode == Mode::Verify || m_verify.load(std::memory_order_relaxed);
	}
	void SetVerify(bool verify) { m_verify.store(verify, std::memory_order_relaxed); }
	// Runtime switch (toggle lookahead): off drops everything queued and resolved.
	void SetActive(bool active);
	[[nodiscard]] bool Active() const { return m_active.load(std::memory_order_relaxed); }
	// Revalidation by page generations (KYTY_LOOKAHEAD_GENERATIONS, default on; toggle
	// lookahead_gen=0 compares bytes again, lookahead_gen_verify=1 also compares and counts
	// disagreements).
	void SetGenerations(bool use, bool verify) {
		m_generations.store(use && m_generations_enabled, std::memory_order_relaxed);
		m_generations_verify.store(verify, std::memory_order_relaxed);
	}
	// Toggle lookahead_fault_skip (default on): programs whose walks ahead fault are walked inline.
	void SetFaultSkip(bool skip);
	// Helpers that resolve (0 = all; toggle lookahead_one=1 gives 1).
	void SetHelperLimit(uint32_t limit);
	// Heap rows for walks ahead (set before jobs are queued).
	void SetRowPeek(PeekRows peek, void* context);
	// Whether the command thread's walks get an image heap (set before jobs are queued).
	void SetImageHeapPresent(bool present);

	static uint64_t Fingerprint(const void* program, uint64_t shader_base, uint64_t indirect_args,
	                            std::span<const uint32_t> workgroup_counts,
	                            std::span<const uint32_t> user_data);

	// Before the scan of a submission (any thread), and when the command thread starts executing
	// it: helpers resolve jobs at most KYTY_LOOKAHEAD_WINDOW (default 6000) ahead of the first job
	// of the submission being executed, so resolutions are fresh and the table holds what comes next.
	void BeginSubmission(uint64_t serial);
	// Serial 0: a submission whose jobs another feeder paces (KYTY_PARSE_AHEAD=feed): no window.
	void Executing(uint64_t serial);

	// Any thread. Sets the job's sequence and fingerprint.
	void Enqueue(LookaheadJob&& job);
	// Command thread: the checked resolution for these inputs, or null (outcome says why). The
	// runtime's image heap and heap rows repeat the resolution's acquisitions.
	std::unique_ptr<Resolution> Take(const void* program,
	                                 const ShaderRecompiler::IR::SrtRuntime& runtime,
	                                 Outcome& outcome);
	// Command thread: an image-heap view it acquired, for walks ahead of the same request.
	void NoteHeapView(const ShaderRecompiler::IR::ImageHeapRequest& request,
	                  const ShaderRecompiler::IR::ImageHeapView&    view);
	// Runs the queued jobs on the calling thread (tests, or a Lookahead without a thread).
	void ResolvePending();

	static bool SameResult(const ShaderRecompiler::IR::ResourceSnapshot&       a_resources,
	                       const ShaderRecompiler::IR::ResourceSpecialization& a_specialization,
	                       const ShaderRecompiler::IR::ResourceSnapshot&       b_resources,
	                       const ShaderRecompiler::IR::ResourceSpecialization& b_specialization);

	struct Stats {
		uint64_t queued = 0, resolved = 0, failed = 0, heap = 0, dropped = 0;
	};
	[[nodiscard]] Stats GetStats() const;

	// Bounds: jobs waiting, resolutions waiting, and how far behind the command thread's last
	// hit a job may be before it is dropped unresolved.
	static constexpr size_t   MaxQueued     = 65536;
	static constexpr size_t   MaxResolved   = 32768;
	static constexpr uint64_t MaxLag        = 32768;
	// Jobs and resolutions this many sequences older than the newest job are dropped (a few
	// frames: the command thread has passed them, or their inputs never came).
	static constexpr uint64_t MaxAge        = 65536;
	// Jobs this many sequences before the executing submission's first job are passed.
	static constexpr uint64_t PassedMargin  = 8192;
	// A program with a job this many sequences ago counts as seen (MissInputs).
	static constexpr uint64_t RecentJobs    = 8192;

private:
	enum class Result : uint8_t { Ok, Failed, Heap };

	// Per helper thread: walk scratch per plan, and programs whose walks keep failing.
	struct Helper {
		struct ProgramState {
			uint32_t failures  = 0;
			uint32_t successes = 0;
			uint32_t faulting  = 0; // Resolves whose walker loads faulted.
		};
		std::unordered_map<const void*, ProgramState> programs;
		uint64_t                                      fault_skip_epoch = 0;
		std::unordered_set<const void*>               skipped;
		std::unordered_map<const ShaderRecompiler::IR::ResourcePlan*,
		                   std::unique_ptr<ShaderRecompiler::IR::WalkScratch>>
		    scratch;
	};

	// Jobs of one fingerprint not yet stored: queued, being resolved, and queued ones the command
	// thread passed (the helpers skip that many).
	struct Pending {
		uint32_t queued  = 0;
		uint32_t running = 0;
		uint32_t cancel  = 0;
	};

	struct HeapKey {
		uint64_t    base = 0, size = 0, step = 0, first = 0, count = 0;
		const void* root = nullptr;
		bool        operator==(const HeapKey&) const = default;
	};
	struct HeapKeyHash {
		size_t operator()(const HeapKey& key) const noexcept;
	};
	static HeapKey MakeHeapKey(const ShaderRecompiler::IR::ImageHeapRequest& request);

	Result Resolve(Helper& helper, const LookaheadJob& job, Resolution& out);
	void   Run(const std::stop_token& stop, uint32_t index);
	// Stale resolutions, and the oldest while the table is full; m_table_mutex held.
	size_t PurgePassed();
	[[nodiscard]] bool Stale(uint64_t sequence) const;
	void NoteInputDifference(const LookaheadJob& job, const ShaderRecompiler::IR::SrtRuntime& runtime);
	void   Store(std::unique_ptr<Resolution> resolution, const std::stop_token* stop);
	void   ResolveOne(Helper& helper, LookaheadJob&& job, const std::stop_token* stop);
	// Takes the next job a helper should resolve (m_queue_mutex held); false when none is left.
	bool   PopJob(LookaheadJob& job, bool windowed = false);
	void   FinishJob(uint64_t fingerprint);
	bool   PredictHeap(const ShaderRecompiler::IR::ImageHeapRequest& request, HeapUse& use) const;
	bool   ReplayHeap(const Resolution& resolution, const ShaderRecompiler::IR::SrtRuntime& runtime);
	std::unique_ptr<Resolution> FindResolution(uint64_t fingerprint, const void* program,
	                                           const ShaderRecompiler::IR::SrtRuntime& runtime);

	const Mode  m_mode;
	const Hooks m_hooks;

	std::atomic<bool>     m_active {true};
	std::atomic<bool>     m_verify {false};
	std::atomic<uint64_t> m_sequence {0};
	std::atomic<uint64_t> m_used_sequence {0}; // The newest job sequence the command thread used.
	std::atomic<PeekRows> m_peek_rows {nullptr};
	std::atomic<void*>    m_peek_context {nullptr};
	std::atomic<bool>     m_image_heap_present {false};
	std::atomic<uint32_t> m_helper_limit {UINT32_MAX};
	std::atomic<bool>     m_fault_skip {true};
	bool                  m_generations_enabled = false;
	std::atomic<bool>     m_generations {false};
	std::atomic<bool>     m_generations_verify {false};
	std::atomic<uint64_t> m_fault_skip_epoch {0};
	std::atomic<uint64_t> m_position {0}; // First job sequence of the submission executing.
	std::deque<std::pair<uint64_t, uint64_t>> m_submissions; // (serial, first sequence); queue mutex.

	mutable std::mutex                       m_queue_mutex;
	std::condition_variable                  m_queue_ready;
	std::condition_variable                  m_job_done;
	std::deque<LookaheadJob>                 m_queue;
	std::unordered_map<uint64_t, Pending>    m_pending;      // By fingerprint.
	std::unordered_map<const void*, LookaheadJob> m_program_jobs; // Program -> its newest job.

	std::mutex              m_table_mutex;
	std::unordered_map<uint64_t, std::deque<std::unique_ptr<Resolution>>> m_table;
	std::deque<std::pair<uint64_t, uint64_t>> m_order; // (fingerprint, sequence), oldest first.
	size_t                                    m_resolved_count = 0;

	mutable std::shared_mutex                              m_heap_mutex;
	std::unordered_map<HeapKey, HeapUse, HeapKeyHash>      m_heap_views;

	Helper m_inline_helper; // ResolvePending.
	std::vector<std::unique_ptr<Helper>> m_helpers;

	std::atomic<uint64_t> m_queued {0}, m_resolved {0}, m_failed {0}, m_heap {0}, m_dropped {0};

	std::vector<std::jthread> m_threads;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_LOOKAHEAD_H_
