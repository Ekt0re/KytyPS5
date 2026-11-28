#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "common/cpuReplay.h"
#include "common/debugCounters.h"
#include "common/perfSummary.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

namespace Libs::Graphics {

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &m_semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_semaphore == nullptr);
}

MasterSemaphore::~MasterSemaphore() {
	m_graphics.device.destroySemaphore(m_semaphore, nullptr);
}

void MasterSemaphore::Refresh() {
	uint64_t   counter = 0;
	const auto result  = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
	if (result == vk::Result::eErrorDeviceLost) {
		GpuBreadcrumbs::ReportDeviceLost(m_graphics, "vkGetSemaphoreCounterValue");
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::MarkSubmitted(uint64_t tick) noexcept {
	m_submitted_tick.store(tick, std::memory_order_release);
	m_submitted_tick.notify_all();
}

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	if (IsFree(tick)) {
		return;
	}
	Common::PerfSummary::ScopedMicros frame_timer(Common::PerfSummary::Counter::FrameWaitGpuUs);
	const Common::CpuPhases::Scope    phase(Common::CpuPhases::Phase::Wait);
	for (auto submitted = m_submitted_tick.load(std::memory_order_acquire); submitted < tick;
	     submitted      = m_submitted_tick.load(std::memory_order_acquire)) {
		m_submitted_tick.wait(submitted, std::memory_order_acquire);
	}

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_semaphore;
	wait_info.pValues        = &tick;

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
	if (result == vk::Result::eErrorDeviceLost) {
		GpuBreadcrumbs::ReportDeviceLost(m_graphics, "vkWaitSemaphores");
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	Refresh();
}

} // namespace Libs::Graphics
