#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SRTGPUFORWARD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SRTGPUFORWARD_H_

#include <cstdint>
#include <utility>
#include <vector>

// SRT GPU forwarding (KYTY_SRT_GPU_FORWARD=1|verify, runtime toggle srt_gpu_forward, off by
// default). An SRT walker load of GPU-written bytes whose value the walk only copies into the
// flattened SRT (the shader's scalar data, never a descriptor, condition or host-read word) does
// not read the bytes back: the walk leaves the word to the GPU, and the upload of the flattened
// SRT is followed by a GPU copy of the guest dword from its cached VRAM buffer into that word.
// The command thread then no longer waits for the GPU (a flush and wait when the producer is
// still in the open command buffer). Compute dispatches only (graphics would have to end the
// render pass for the copy). verify: walks read back as before (the results used are the
// readback's) and the GPU copies go to a check buffer, compared with the readback values.
namespace Libs::Graphics::SrtGpuForward {

enum class Mode : uint8_t { Off, On, Verify };

// The mode for the walk about to start (env + toggle, refreshed every 256 calls); GPU thread.
[[nodiscard]] Mode Refresh() noexcept;
[[nodiscard]] Mode EnvMode() noexcept;

// One deferred word: (flattened-SRT word, guest address).
using Entry = std::pair<uint32_t, uint64_t>;

// While a Scope is alive on the GPU thread, forwarded walker loads may be deferred.
class Scope {
public:
	// `forward`: flat-only walker loads may be deferred too (else only branch loads' words).
	explicit Scope(Mode mode, bool forward = true) noexcept;
	~Scope();
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;
	// The deferred words of the walk (one per word, the last address wins), moved out.
	void Take(std::vector<Entry>& entries, std::vector<uint32_t>& expected);
};

[[nodiscard]] Mode Active() noexcept;
[[nodiscard]] bool ForwardAllowed() noexcept;
// The walker's forwarded load decided to leave `flat_offset` to the GPU; `expected` is the value
// read back (verify mode only).
void Defer(uint32_t flat_offset, uint64_t address, uint32_t expected);

// Branch union (KYTY_SRT_BRANCH_UNION=1|verify, toggle srt_branch_union, off by default): a walker
// load that only branch conditions use (SrtWalker's branch load), whose readback would flush and
// wait for the open command buffer, is left unknown: the walk reaches both successors and binds the
// union of their resources; flattened-SRT words that are the load itself are copied on the GPU.
// verify: walks with the union, then walks plainly (whose results are used) and counts resources
// the plain walk binds that the union walk did not bind identically.
[[nodiscard]] Mode BranchRefresh() noexcept;
[[nodiscard]] Mode BranchEnvMode() noexcept;
// While true on the GPU thread, branch loads may be left unknown.
void               SetBranchActive(bool active) noexcept;
[[nodiscard]] bool BranchActive() noexcept;
void               NoteBranchUnknown() noexcept;
[[nodiscard]] bool TakeBranchUnknown() noexcept; // Whether the walk left any load unknown.

enum class Counter : uint8_t {
	Deferred,
	Copied,
	CpuFallback,
	Walks,
	WalksDeferred,
	UnionWalks,      // Walks that left a branch load unknown.
	UnionUnknowns,   // Branch loads left unknown.
	UnionFallbacks,  // Union walks that failed and were redone plainly.
	UnionVerified,   // verify: walks compared.
	UnionMismatches, // verify: walks whose plain resources the union walk did not cover.
	UnionNullRanges, // Oversized storage buffers of union walks bound as null.
	Count
};
void Add(Counter counter, uint64_t value = 1) noexcept;
// Prints "[srtgpu-fwd]" every 10 s (GPU thread) with the verify results passed in.
void Report(uint64_t checked, uint64_t mismatches);

} // namespace Libs::Graphics::SrtGpuForward

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SRTGPUFORWARD_H_
