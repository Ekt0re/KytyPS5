#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PARSE_AHEAD_RUNTIME_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PARSE_AHEAD_RUNTIME_H

#include "graphics/guest_gpu/command_processor/aheadFeed.h"

#include <cstdint>
#include <functional>
#include <span>

namespace Libs::Graphics {

class RenderContext;

// KYTY_PARSE_AHEAD (experiment PARX, off by default):
//   1       a parse thread decodes every submission ahead of the command thread into the feed;
//           the command thread retires what it passes and counts how far ahead the feed was;
//   verify  as 1, and the command thread compares the program inputs of every op with its own;
//   feed    as verify, and the parse thread (not the submit-time prescan) also feeds translate-
//           ahead and KYTY_LOOKAHEAD. The runtime toggle parse_feed=0|1 switches between the two
//           feeders per submission (abrun).
namespace ParseAheadRuntime {

enum class Mode : uint8_t { Off, On, Verify, Feed };
Mode GetMode();
[[nodiscard]] inline bool Active() {
	return GetMode() != Mode::Off;
}

using Sink = std::function<void(const AheadOp& op, bool feed)>;
void Start(RenderContext& renderer, Sink sink);
void Stop();

// Submit side (GuestGpu::Enqueue, queue lock held: the order of each queue).
[[nodiscard]] bool FeedFlag();
void OnSubmit(uint32_t queue, uint64_t submission_id, std::span<const uint32_t> commands, bool feed);
void OnSuspendPoint();

// Command thread: the op it is about to run. The registers are its own at that point.
void OnExecOp(uint32_t queue, uint64_t submission_id, uint32_t ordinal, const uint32_t* packet,
              uint32_t dwords, const HW::Context& ctx, const HW::Shader& sh);

// For readers ahead (resolve helpers): null when off.
AheadFeed* Feed();

} // namespace ParseAheadRuntime

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PARSE_AHEAD_RUNTIME_H
