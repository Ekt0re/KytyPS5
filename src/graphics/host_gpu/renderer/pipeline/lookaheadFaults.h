#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_LOOKAHEADFAULTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_LOOKAHEADFAULTS_H_

#include <cstdint>

namespace Libs::Graphics {

// KYTY_LOOKAHEAD: walker loads of a walk ahead that the exception handler served (each a fault
// with signal delivery), counted per thread. The helpers stop walking programs whose walks fault.
inline thread_local uint32_t t_lookahead_faults = 0;

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_LOOKAHEADFAULTS_H_
