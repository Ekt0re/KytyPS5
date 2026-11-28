#include "graphics/host_gpu/renderer/cache/chunkStats.h"

#include "kernel/memory.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Libs::Graphics::ChunkStats {

bool ReadGuest(uint64_t address, void* data, uint64_t size) {
	if (LibKernel::Memory::CopySparseMemory(address, data, size)) {
		return true;
	}
#if defined(_WIN32)
	SIZE_T read = 0;
	return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address), data,
	                         static_cast<SIZE_T>(size), &read) != 0 &&
	       read == size;
#else
	(void)address;
	(void)data;
	(void)size;
	return false;
#endif
}

} // namespace Libs::Graphics::ChunkStats
