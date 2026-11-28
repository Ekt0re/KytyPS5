#include "common/compilePause.h"

#include <cstdio>
#include <cstdlib>

namespace {

using Change = Common::CompilePause::FrameStallTracker::Change;
using Tracker = Common::CompilePause::FrameStallTracker;

void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "AsyncPlanTests: failed: %s\n", message);
		std::abort();
	}
}

void TestFrameStallTracker() {
	Tracker off;
	Change  change = Change::None;
	Check(!off.Update(5, 1'000, 0, &change) && change == Change::None,
	      "a zero threshold never starts a stall");
	Check(!off.Update(5, 100'000, 0, &change) && off.frame == ~uint64_t {0},
	      "disabled tracking leaves its frame state untouched");

	Tracker tracker;
	Check(!tracker.Update(1, 0, 2'000, &change) && change == Change::None, "first draw");
	Check(!tracker.Update(2, 1'500, 2'000, &change) && change == Change::None, "new frame");
	Check(!tracker.Update(2, 3'499, 2'000, &change) && change == Change::None,
	      "just under the threshold");
	Check(tracker.Update(2, 3'500, 2'000, &change) && change == Change::Started,
	      "stall starts at the threshold");
	Check(tracker.Update(2, 9'000, 2'000, &change) && change == Change::None,
	      "stall continues without another edge");
	Check(tracker.deferred == 0 && tracker.deferred_total == 0,
	      "seeing draws during a stall does not count them as skipped");
	tracker.NoteDeferred();
	tracker.NoteDeferred();
	Check(tracker.deferred == 2 && tracker.deferred_total == 2, "actual skips are counted");
	Check(!tracker.Update(3, 9'100, 2'000, &change) && change == Change::Ended,
	      "the next frame ends the stall");
	Check(tracker.deferred == 2, "the ended stall keeps its count for reporting");
	Check(!tracker.Update(3, 11'000, 2'000, &change) && change == Change::None,
	      "the new frame gets a new clock origin");
	Check(tracker.Update(3, 11'100, 2'000, &change) && change == Change::Started,
	      "a second stall starts independently");
	Check(tracker.deferred == 0 && tracker.deferred_total == 2,
	      "the per-stall count resets but the total remains");
	tracker.NoteDeferred();
	Check(tracker.deferred == 1 && tracker.deferred_total == 3, "the second stall is counted");

	Tracker backwards;
	Check(!backwards.Update(1, 5'000, 2'000, &change), "clock starts");
	Check(!backwards.Update(1, 1'000, 2'000, &change) && change == Change::None,
	      "a backwards clock does not start a stall");
}

void TestTargetHistory() {
	using History = Common::CompilePause::TargetHistoryMap;

	History history;
	Check(!history.Note(0x1000, 1), "the first draw of a target is new");
	Check(!history.Note(0x1000, 2), "two draws are still rare");
	Check(history.Note(0x1000, 3), "three draws in the last six frames count as redrawn");
	Check(history.Note(0x1000, 4), "the history keeps shifting forward");
	Check(!history.Note(0x1000, 20), "a long gap resets the history to one draw");
	Check(!history.Note(0x1000, 21), "the target is rare again after the gap");
	Check(history.Note(0x1000, 22), "three fresh draws mark it redrawn again");
	Check(history.Contains(0x1000) && history.Size() == 1, "one target has one history");

	History eviction;
	for (uint64_t address = 1; address <= History::MaxTargets; ++address) {
		eviction.Note(address, 1);
	}
	Check(eviction.Size() == History::MaxTargets, "the map fills to its cap");
	// Over the cap, one pass drops every target not drawn in the last eight frames and keeps the
	// target drawn on this frame, instead of scanning for the oldest on every draw.
	eviction.Note(History::MaxTargets + 1, 100);
	Check(eviction.Size() == 1, "all stale targets go in one pass");
	Check(eviction.Contains(History::MaxTargets + 1), "the newest target survives eviction");
	Check(!eviction.Contains(1), "an old target is gone");

	// The keep/drop boundary is strict: eight frames back is still inside the window, nine is not.
	History boundary;
	for (uint64_t address = 1; address <= History::MaxTargets - 2; ++address) {
		boundary.Note(address, 1);
	}
	boundary.Note(0x10000, 9);  // nine frames back at now 18
	boundary.Note(0x20000, 10); // eight frames back at now 18
	Check(!boundary.Note(0x30000, 18), "a new target is still rare at the cap");
	Check(boundary.Size() == 2, "one pass removes only targets older than eight frames");
	Check(boundary.Contains(0x20000), "frame + 8 == now is kept");
	Check(!boundary.Contains(0x10000), "frame + 9 is dropped");

	// If every entry is inside the window, one pass cannot get under the cap; the caller still
	// gets its redrawn answer and the map clears for the next frame.
	History fallback;
	for (uint64_t address = 1; address <= History::MaxTargets; ++address) {
		fallback.Note(address, 1);
	}
	Check(!fallback.Note(History::MaxTargets + 1, 9), "the last target is new even on a clear");
	Check(fallback.Size() == 0, "the map clears when no entry is old enough to drop");
}

void TestDrawSkipExclusions() {
	using Common::CompilePause::DecideDrawSkip;
	auto decision = DecideDrawSkip({1, false, false, false, false});
	Check(decision.skippable && !decision.deferred_by_switch,
	      "an ordinary draw is skippable in async mode one");

	decision = DecideDrawSkip({1, true, false, false, true});
	Check(!decision.skippable, "a full-screen draw never waits less, even when deferrable");
	decision = DecideDrawSkip({1, false, true, false, true});
	Check(!decision.skippable, "a shader-write draw is never deferrable");
	decision = DecideDrawSkip({1, false, false, true, false});
	Check(!decision.skippable && !decision.deferred_by_switch,
	      "a depth writer needs the switch to be deferrable");
	decision = DecideDrawSkip({1, false, false, true, true});
	Check(decision.skippable && decision.deferred_by_switch,
	      "the switch defers exactly the depth-writer draws");
	decision = DecideDrawSkip({2, false, false, true, false});
	Check(decision.skippable && !decision.deferred_by_switch,
	      "mode two skips depth writers without the switch");
	decision = DecideDrawSkip({3, false, false, false, false});
	Check(decision.skippable && !decision.deferred_by_switch, "mode three skips ordinary draws");
	decision = DecideDrawSkip({3, false, false, true, true});
	Check(decision.skippable && decision.deferred_by_switch,
	      "mode three takes the mode-one depth-writer branch");
	decision = DecideDrawSkip({3, false, false, true, false});
	Check(!decision.skippable && !decision.deferred_by_switch,
	      "mode three needs the switch for a depth writer too");
	decision = DecideDrawSkip({0, false, false, false, true});
	Check(!decision.skippable && !decision.deferred_by_switch,
	      "async mode off waits regardless of the switch");
}

} // namespace

int main() {
	TestFrameStallTracker();
	TestTargetHistory();
	TestDrawSkipExclusions();
	std::printf("AsyncPlanTests: all passed\n");
	return 0;
}
