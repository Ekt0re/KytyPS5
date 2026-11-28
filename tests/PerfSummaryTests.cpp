#include "common/frameHoles.h"
#include "common/perfSummary.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include <gtest/gtest.h>

namespace {

using namespace Common::PerfSummary;

TEST(PerfSummaryFrame, LineReportsPresentedFramesAndTimeSplit) {
	const auto line = Detail::FormatFrameLine(5.0, 2, 24'000, 6'000, 4'000, 10, 7, 3);
	EXPECT_NE(line.find("[frame] secs=5.0 frames=2"), std::string::npos) << line;
	EXPECT_NE(line.find("wait_gpu_ms=24.000 wait_guest_ms=6.000 materialize_ms=4.000"),
	          std::string::npos)
	    << line;
	EXPECT_NE(line.find("ms/frame wait_gpu=12.000 wait_guest=3.000 materialize=2.000"),
	          std::string::npos)
	    << line;
	EXPECT_NE(line.find("module_lookups=10 module_hits=7 module_misses=3"), std::string::npos)
	    << line;
}

TEST(PerfSummaryFrame, ZeroFramesDoesNotDivideByZero) {
	const auto line = Detail::FormatFrameLine(5.0, 0, 1'000, 2'000, 3'000, 0, 0, 0);
	EXPECT_NE(line.find("frames=0"), std::string::npos) << line;
	EXPECT_NE(line.find("ms/frame wait_gpu=0.000 wait_guest=0.000 materialize=0.000"),
	          std::string::npos)
	    << line;
}

TEST(PerfSummaryFrame, ModuleMissWarningNeedsSustainedStreakAndMoreMissesThanHits) {
	EXPECT_TRUE(Detail::FormatFrameWarning(7, 3, 9.9).empty());
	EXPECT_TRUE(Detail::FormatFrameWarning(7, 3, 10.0).empty()); // More hits than misses.
	EXPECT_TRUE(Detail::FormatFrameWarning(3, 3, 20.0).empty()); // Equal.
	EXPECT_TRUE(Detail::FormatFrameWarning(0, 0, 20.0).empty()); // No lookups.
	const auto warning = Detail::FormatFrameWarning(3, 7, 10.0);
	EXPECT_NE(warning.find("[frame] WARNING module-misses"), std::string::npos) << warning;
	EXPECT_NE(warning.find("hits=3 misses=7"), std::string::npos) << warning;
}

TEST(PerfSummaryFrame, AddAccumulatesCountersOnlyWhileEnabled) {
	const auto index = static_cast<size_t>(Counter::FrameWaitGpuUs);
	const auto before = Detail::g_counters[index].load(std::memory_order_relaxed);
	Add(Counter::FrameWaitGpuUs, 25);
	EXPECT_EQ(Detail::g_counters[index].load(std::memory_order_relaxed), before);
	Detail::g_enabled.store(true, std::memory_order_relaxed);
	Add(Counter::FrameWaitGpuUs, 25);
	Add(Counter::FrameModuleMisses, 2);
	Detail::g_enabled.store(false, std::memory_order_relaxed);
	EXPECT_EQ(Detail::g_counters[index].load(std::memory_order_relaxed), before + 25);
	EXPECT_EQ(Detail::g_counters[static_cast<size_t>(Counter::FrameModuleMisses)].load(
	              std::memory_order_relaxed),
	          2u);
}

TEST(PerfSummaryFrameHoles, LineCountsReasonsAndDistinctTargets) {
	using namespace Common::FrameHoles;
	Tracker                  tracker;
	EXPECT_TRUE(tracker.TakeFrameLine(1).empty());
	const uint64_t rt_addrs[]  = {0x100010000ull, 0x100020000ull};
	const uint64_t buf_addrs[] = {0x100020000ull, 0x100030000ull};
	tracker.RecordDraw(DrawSkipReason::PipelineBuilding, rt_addrs);
	tracker.RecordDraw(DrawSkipReason::FailedShader, {rt_addrs, 1});
	tracker.RecordDispatch(DispatchSkipReason::NullShader, buf_addrs);
	tracker.RecordDispatch(DispatchSkipReason::Tainted, {buf_addrs + 1, 1});
	tracker.RecordDispatch(DispatchSkipReason::Refused);
	const auto snapshot = tracker.TakeSnapshot();
	const auto line     = Detail::FormatFrameHolesLine(42, snapshot);
	EXPECT_NE(line.find("[frame-holes] frame=42 draws skipped=2 (pipeline-building=1, "
	                    "failed-shader=1)"),
	          std::string::npos)
	    << line;
	EXPECT_NE(line.find("dispatches skipped=3 (tainted=1, refused=1, null-shader=1)"), std::string::npos)
	    << line;
	EXPECT_NE(line.find("targets affected=3 (0x000100010000, 0x000100020000, 0x000100030000)"),
	          std::string::npos)
	    << line;
	EXPECT_TRUE(tracker.TakeFrameLine(43).empty());
}

TEST(PerfSummaryFrameHoles, TargetTableIsBoundedAndReportsOverflow) {
	using namespace Common::FrameHoles;
	Tracker tracker;
	for (uint64_t i = 1; i <= Tracker::MaxTrackedTargets + 4u; i++) {
		tracker.RecordDraw(DrawSkipReason::NoTargets, {&i, 1});
	}
	const auto line = tracker.TakeFrameLine(7);
	EXPECT_NE(line.find("targets affected=20"), std::string::npos) << line;
	EXPECT_NE(line.find(", +12 more"), std::string::npos) << line;
}

TEST(PerfSummaryFrameHoles, RecordingIsSilentWhileTheSwitchIsOff) {
	using namespace Common::FrameHoles;
	EXPECT_FALSE(Common::FrameHoles::Enabled());
	Global().TakeSnapshot();
	NoteDrawSkip(DrawSkipReason::NoTargets);
	NoteDispatchSkip(DispatchSkipReason::NullShader);
	NoteFrameHolesFrame(Common::PerfSummary::Frames());
	EXPECT_TRUE(Common::PerfSummary::FrameHolesEnabled() == false);
	EXPECT_TRUE(Global().TakeSnapshot().Empty());
}

// Runs one reporter interval into a temporary file and returns what it printed.
std::string ReportOnce(const char* tag) {
	std::FILE* out = std::tmpfile();
	Detail::ReportInterval(out, tag);
	std::fflush(out);
	std::rewind(out);
	std::string text;
	char        buffer[4096];
	while (const auto n = std::fread(buffer, 1, sizeof(buffer), out)) {
		text.append(buffer, n);
	}
	std::fclose(out);
	return text;
}

void ResetReporter() {
	Detail::g_enabled.store(false, std::memory_order_relaxed);
	Detail::g_frame_holes.store(false, std::memory_order_relaxed);
	Common::FrameHoles::SetEnabled(false);
	Common::FrameHoles::Global().TakeSnapshot();
}

// KYTY_FRAME_HOLES=1 on its own: the interval prints the queued hole line (numbered with the
// flip counter, which therefore has to count) and not the multi-kilobyte counter line.
TEST(PerfSummaryFrameHoles, HolesAloneStillPrintTheirLineButNotTheCounterLine) {
	using namespace Common::FrameHoles;
	Detail::Configure(false, false, false, true);
	EXPECT_TRUE(Common::PerfSummary::Enabled()); // Counters run: the frame number is Flips.
	Add(Counter::Flips);
	Add(Counter::Flips);
	NoteDrawSkip(DrawSkipReason::NoTargets);
	NoteFrameHolesFrame(Frames());
	const auto text = ReportOnce("t=5");
	ResetReporter();
	EXPECT_NE(text.find("[frame-holes] frame="), std::string::npos) << text;
	EXPECT_NE(text.find("draws skipped=1 (no-targets=1)"), std::string::npos) << text;
	EXPECT_EQ(text.find("PerfSummary "), std::string::npos) << text;
}

TEST(PerfSummaryFrameHoles, CounterLineStaysUnderItsOwnSwitch) {
	Detail::Configure(true, false, false, false);
	const auto text = ReportOnce("t=5");
	ResetReporter();
	EXPECT_NE(text.find("PerfSummary t=5 secs="), std::string::npos) << text;
	EXPECT_EQ(text.find("[frame-holes]"), std::string::npos) << text;
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
