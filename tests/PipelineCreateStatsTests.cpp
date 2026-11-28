#include "graphics/host_gpu/renderer/pipeline/createStats.h"

#include "common/reportLines.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "PipelineCreateStatsTests: failed: %s\n", message);
		std::abort();
	}
}

namespace CS = Libs::Graphics::CreateStats;

void TestBucketEdges() {
	Check(CS::Bucket(0) == 0 && CS::Bucket(9'999) == 0 && CS::Bucket(10'000) == 1 &&
	          CS::Bucket(99'999) == 1 && CS::Bucket(100'000) == 2 &&
	          CS::Bucket(999'999) == 2 && CS::Bucket(1'000'000) == 3 &&
	          CS::Bucket(10'000'000) == 4,
	      "bucket edges");
	Check(CS::BucketCount == 5, "five buckets");
}

void TestSyntheticEvents() {
	CS::Totals totals;
	CS::Enter(totals);
	CS::Enter(totals);
	CS::Leave(totals, totals.compute, 4'000, true, true, 3'000'000);
	CS::Leave(totals, totals.compute, 2'500'000, true, false, 2'400'000'000);
	CS::Enter(totals);
	CS::Leave(totals, totals.graphics, 500, false, false, 0);
	const auto line = CS::Line(totals);
	Check(line.find("cs n=2 wall=2504ms driver=2403ms max=2500ms cache-hit=1/2 <10ms=1 "
	                "<100ms=0 <1s=0 <10s=1 >=10s=0") != std::string::npos,
	      "compute figures");
	Check(line.find("gfx n=1") != std::string::npos &&
	          line.find("cache-hit=0/0") != std::string::npos,
	      "graphics figures");
	Check(line.find("in-driver now=0 peak=2") != std::string::npos, "concurrency");
}

void TestEmptyAndInvalidFeedback() {
	CS::Totals totals;
	Check(CS::Line(totals).find("[pipeline-create] cs n=0") != std::string::npos, "empty line");
	CS::Enter(totals);
	CS::Leave(totals, totals.compute, 10'000'000, false, true, 1'000);
	const auto line = CS::Line(totals);
	Check(line.find("cache-hit=0/0") != std::string::npos &&
	          line.find(">=10s=1") != std::string::npos,
	      "invalid feedback is not counted as a hit");
}

// One sample per driver call, tagged by whether the call passed a VkPipelineCache.
void TestPathTagging() {
	CS::Totals totals;
	CS::Enter(totals);
	CS::Leave(totals, totals.graphics, 3'000, true, true, 2'000'000, true);   // Pipeline cache.
	CS::Enter(totals);
	CS::Leave(totals, totals.graphics, 40'000, false, false, 0, false);       // Binary store.
	CS::Enter(totals);
	CS::Leave(totals, totals.graphics, 50'000, false, false, 0, false);       // Binary store.
	const auto line = CS::Line(totals);
	Check(line.find("gfx n=3 ") != std::string::npos, "every driver call is a sample");
	Check(line.find("gfx n=3") != std::string::npos &&
	          line.find("cache-calls=1 binary-calls=2") != std::string::npos,
	      "calls are tagged by path");
	Check(line.find("cs n=0") != std::string::npos &&
	          line.find("cache-calls=0 binary-calls=0; gfx") != std::string::npos,
	      "compute is untouched");
}

// Cache hits are counted only over calls that passed a cache: a binary-store call never enters
// the denominator, whatever its feedback says.
void TestHitDenominatorOnlyCountsCacheCalls() {
	CS::Totals totals;
	for (int i = 0; i < 3; i++) {
		CS::Enter(totals);
		CS::Leave(totals, totals.compute, 2'000, true, false, 1'000'000, false);
	}
	Check(CS::Line(totals).find("cs n=3 wall=6ms driver=3ms max=2ms cache-hit=0/0 ") !=
	          std::string::npos,
	      "binary-store calls are not in the denominator");
	CS::Enter(totals);
	CS::Leave(totals, totals.compute, 2'000, true, true, 1'000'000, true);
	CS::Enter(totals);
	CS::Leave(totals, totals.compute, 900'000, true, false, 800'000'000, true);
	Check(CS::Line(totals).find("cs n=5 ") != std::string::npos &&
	          CS::Line(totals).find("cache-hit=1/2") != std::string::npos,
	      "one hit over the two cache calls");
}

// The periodic line is a registered source: one line per interval, the same text as Line().
void TestPeriodicLineIsRegisteredAndCollected() {
	Check(Common::ReportLines::Collect().empty(), "nothing registered, nothing printed");
	Check(CS::RegisterPeriodicLine() && CS::RegisterPeriodicLine(), "registers once");
	CS::Enter(CS::Global());
	CS::Leave(CS::Global(), CS::Global().graphics, 1'000, true, true, 500'000, true);
	const auto text = Common::ReportLines::Collect();
	Check(text.rfind("[pipeline-create] cs n=0 ", 0) == 0, "starts with the line tag");
	Check(text.find("; gfx n=1 ") != std::string::npos &&
	          text.find("cache-hit=1/1") != std::string::npos,
	      "carries the process totals");
	Check(!text.empty() && text.back() == '\n' && text.find('\n') == text.size() - 1,
	      "exactly one newline-terminated line");
}

} // namespace

int main() {
	TestBucketEdges();
	TestSyntheticEvents();
	TestEmptyAndInvalidFeedback();
	TestPathTagging();
	TestHitDenominatorOnlyCountsCacheCalls();
	TestPeriodicLineIsRegisteredAndCollected();
	std::puts("PipelineCreateStatsTests: ok");
	return 0;
}
