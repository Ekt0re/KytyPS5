#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SRTREADSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SRTREADSTATS_H_

#include <cstdint>
#include <span>

// KYTY_SRTGPU_STATS=1: classifies the command thread's reads of GPU-written guest bytes that go
// through LibKernel::Memory::TryReadBufferBacking (readback origin "shader"): which host code
// asked (site), for which shader program, which readback path served it, how long it took,
// whether the bytes it asked for changed, and for SRT walker loads whether the value can only
// have been forwarded into the flattened SRT. One "[srtgpu]" summary on stderr every 10 s.
namespace Libs::Graphics::SrtReadStats {

enum class Site : uint8_t {
	Other,  // No scope named it.
	Walker, // An SRT walker load the walker guard served (GuardedWalkerLoad).
	Table,  // A table read of resource materialization (descriptor tables, indirect args).
	Const,  // pipelineCache's single-dword constant reads.
	Vertex, // Vertex attribute tables (shader.cpp).
	Live,   // Raw command buffer live-range refresh.
	Count
};

enum class Path : uint8_t { None, CopyQueue, Fused, Detached, Flush, InPlace, Mirror, Count };

[[nodiscard]] bool Enabled() noexcept;

namespace Detail {
inline thread_local Site     g_site    = Site::Other;
inline thread_local uint64_t g_program = 0;
inline thread_local Path     g_path    = Path::None;
} // namespace Detail

class SiteScope {
public:
	explicit SiteScope(Site site) noexcept: m_saved(Detail::g_site) {
		if (m_saved == Site::Other) Detail::g_site = site;
	}
	~SiteScope() { Detail::g_site = m_saved; }
	SiteScope(const SiteScope&)            = delete;
	SiteScope& operator=(const SiteScope&) = delete;

private:
	Site m_saved;
};

class ProgramScope {
public:
	explicit ProgramScope(uint64_t program) noexcept: m_saved(Detail::g_program) {
		Detail::g_program = program;
	}
	~ProgramScope() { Detail::g_program = m_saved; }
	ProgramScope(const ProgramScope&)            = delete;
	ProgramScope& operator=(const ProgramScope&) = delete;

private:
	uint64_t m_saved;
};

// The buffer cache names the path of the download it just did.
inline void NotePath(Path path) noexcept {
	Detail::g_path = path;
}
inline void ResetPath() noexcept {
	Detail::g_path = Path::None;
}
[[nodiscard]] inline Path LastPath() noexcept {
	return Detail::g_path;
}

// Producer tracking (round 2): the program of the draw/dispatch being recorded (0 for draws),
// its writes and device-address writes, the end of each operation, and why a readback flushed.
void SetWriter(uint64_t program) noexcept;
void NoteWrite(uint64_t begin, uint64_t end);
void NoteAddressWrite();
void NoteOpEnd() noexcept;
void NoteFlushReason(bool unsubmitted, bool device_address) noexcept;

// One read of GPU-dirty bytes: `us` from the first look at the bytes to the published copy.
void NoteRead(uint64_t address, uint64_t size, uint64_t us, bool changed, bool mirror_hit,
              uint32_t value = 0, uint32_t before = 0);
// After a walk: the values its readback-served loads returned, against the flattened SRT.
void NoteWalkValues(std::span<const uint32_t> flat);
// Called by the walker guard for a load served by a readback.
void NoteWalkerValue(uint32_t value);

} // namespace Libs::Graphics::SrtReadStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SRTREADSTATS_H_
