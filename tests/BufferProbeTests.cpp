#include "graphics/host_gpu/renderer/pipeline/bufferProbe.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace Libs::Graphics;

// The filter is templated on ranges; production gives it BufferSource, the test gives it this.
struct TestRange {
	uint64_t address;
	uint64_t size;
};

TEST(BufferProbe, IdenticalBytesDoNotDiffer) {
	std::vector<uint8_t> guest(3 * 4096 + 100, 0);
	const auto           host = guest;
	const auto           c    = BufferProbe::Compare(guest.data(), host.data(), guest.size());
	EXPECT_FALSE(c.Differs());
	EXPECT_EQ(c.first_diff, UINT64_MAX);
	EXPECT_EQ(c.differing_pages, 0u);
	EXPECT_EQ(c.total_pages, 4u);
}

TEST(BufferProbe, FirstDifferencePagesAndPreviewWords) {
	std::vector<uint8_t> guest(3 * 4096 + 100, 0);
	auto                 host = guest;
	host[4096 + 7]          = 0xab;
	host[3 * 4096 + 5]      = 1;
	host[3 * 4096 + 99]     = 2;
	for (uint32_t i = 0; i < BufferProbe::PreviewWords; i++) {
		guest[i * 4] = static_cast<uint8_t>(i + 1);
		host[i * 4]  = static_cast<uint8_t>(i + 1);
	}
	const auto c = BufferProbe::Compare(guest.data(), host.data(), guest.size());
	EXPECT_TRUE(c.Differs());
	EXPECT_EQ(c.first_diff, 4096u + 7u);
	EXPECT_EQ(c.differing_pages, 2u);
	EXPECT_EQ(c.differing_bytes, 3u);
	EXPECT_EQ(c.guest_head[0], 1u);
	EXPECT_EQ(c.host_head[BufferProbe::PreviewWords - 1], BufferProbe::PreviewWords);
	// The words around the difference start at the dword that holds it.
	EXPECT_EQ(c.host_at_diff[0], 0xab000000u);
	EXPECT_EQ(c.guest_at_diff[0], 0u);
}

TEST(BufferProbe, ShortBufferReadsZeroPastTheEnd) {
	const uint8_t a[6] {1, 0, 0, 0, 9, 9};
	const uint8_t b[6] {1, 0, 0, 0, 9, 8};
	const auto    c = BufferProbe::Compare(a, b, 6);
	EXPECT_EQ(c.first_diff, 5u);
	EXPECT_EQ(c.host_head[2], 0u);
	EXPECT_EQ(c.guest_head[1], 0x0909u);
}

TEST(BufferProbe, CacheStateClassifiesExpectedDifferences) {
	using BufferProbe::CacheState;
	EXPECT_EQ(BufferProbe::ClassifyCacheState(false, false), CacheState::Synced);
	EXPECT_EQ(BufferProbe::ClassifyCacheState(true, false), CacheState::CpuDirty);
	EXPECT_EQ(BufferProbe::ClassifyCacheState(false, true), CacheState::GpuDirty);
	EXPECT_EQ(BufferProbe::ClassifyCacheState(true, true), CacheState::Both);
	BufferProbe::Comparison same;
	BufferProbe::Comparison different;
	different.first_diff = 4;
	EXPECT_FALSE(BufferProbe::IsUnexpectedDifference(same, CacheState::Synced));
	EXPECT_TRUE(BufferProbe::IsUnexpectedDifference(different, CacheState::Synced));
	EXPECT_TRUE(BufferProbe::IsUnexpectedDifference(different, CacheState::CpuDirty));
	EXPECT_FALSE(BufferProbe::IsUnexpectedDifference(different, CacheState::GpuDirty));
	EXPECT_FALSE(BufferProbe::IsUnexpectedDifference(different, CacheState::Both));
}

TEST(BufferProbe, LineReportsFieldsWithoutProgramIdentity) {
	BufferProbe::Comparison c;
	c.compared_bytes   = 8192;
	c.total_pages      = 2;
	c.first_diff       = 0x1004;
	c.differing_pages  = 1;
	c.differing_bytes  = 4;
	const auto line     = BufferProbe::FormatLine(3, 1, 0x200008c000ull, 8192, true,
	                                              BufferProbe::CacheState::Synced, true, c);
	EXPECT_NE(line.find("[buffer-probe] dispatch=3 buf=1"), std::string::npos) << line;
	EXPECT_NE(line.find("first_diff=0x1004"), std::string::npos) << line;
	EXPECT_NE(line.find("pages_differ=1/2"), std::string::npos) << line;
	EXPECT_NE(line.find("cache=synced"), std::string::npos) << line;
	EXPECT_NE(line.find("UNEXPECTED"), std::string::npos) << line;
	EXPECT_EQ(line.find("shader="), std::string::npos) << line;

	BufferProbe::Comparison none;
	const auto               ok = BufferProbe::FormatLine(1, 0, 0x1000, 16, false,
	                                                      BufferProbe::CacheState::GpuDirty, false,
	                                                      none);
	EXPECT_NE(ok.find("first_diff=none"), std::string::npos) << ok;
	EXPECT_NE(ok.find("guest=unreadable"), std::string::npos) << ok;
	EXPECT_EQ(ok.find("UNEXPECTED"), std::string::npos) << ok;
}

TEST(BufferProbe, FindsSplitAliasesButNotMatchingViews) {
	using AliasBinding    = BufferProbe::AliasBinding;
	using AliasKind       = BufferProbe::AliasKind;
	const AliasBinding x {1, 0x1000, 0x100, 0x2000, false};
	// Two bindings of one guest range resolved to different host offsets of one buffer.
	const AliasBinding split {2, 0x1000, 0x100, 0x3000, true};
	EXPECT_EQ(BufferProbe::FindAlias(x, split, true), AliasKind::SameHostDifferentOffset);
	EXPECT_STREQ(BufferProbe::AliasReason(AliasKind::SameHostDifferentOffset),
	             "same buffer, different offsets");

	// The same offset-from-guest-address is one view, not a split.
	const AliasBinding view {3, 0x1000, 0x100, 0x2000, false};
	EXPECT_EQ(BufferProbe::FindAlias(x, view, true), AliasKind::None);
	// Different host buffers covering overlapping guest bytes are split too.
	const AliasBinding other {4, 0x1080, 0x40, 0x9000, false};
	EXPECT_EQ(BufferProbe::FindAlias(x, other, false), AliasKind::DifferentHost);
	EXPECT_STREQ(BufferProbe::AliasReason(AliasKind::DifferentHost), "different buffers");
	// Disjoint guest ranges cannot alias.
	const AliasBinding apart {5, 0x2000, 0x40, 0x9000, false};
	EXPECT_EQ(BufferProbe::FindAlias(x, apart, false), AliasKind::None);

	// Two views of the shared stream buffer follow the same rule as two views of one buffer.
	const AliasBinding stream_a {6, 0x4000, 0x40, 0x5000, false};
	const AliasBinding stream_b {7, 0x4000, 0x40, 0x6000, false};
	EXPECT_EQ(BufferProbe::FindAlias(stream_a, stream_b, true),
	          AliasKind::SameHostDifferentOffset);
}

TEST(BufferProbe, FilterIsInactiveWhenUnset) {
	const std::vector<TestRange> ranges {{0x1000, 0x100}};
	EXPECT_FALSE(BufferProbe::Filter::Parse(nullptr).Active());
	EXPECT_TRUE(BufferProbe::Filter::Parse(nullptr).Matches(0x2a, ranges));
	EXPECT_TRUE(BufferProbe::Filter::Parse("").Matches(0x2a, ranges));
	EXPECT_FALSE(BufferProbe::Filter::Parse("  ").Active());
}

TEST(BufferProbe, FilterParsesHashesAndGuestRanges) {
	const std::vector<TestRange> ranges {{0x1000, 0x100}, {0x5000, 0x40}};

	const auto hashes = BufferProbe::Filter::Parse("0x2a, 2B, nope");
	EXPECT_TRUE(hashes.Active());
	EXPECT_TRUE(hashes.Matches(0x2a, ranges));
	EXPECT_TRUE(hashes.Matches(0x2b, ranges));
	EXPECT_FALSE(hashes.Matches(0x2c, ranges));

	const auto by_range = BufferProbe::Filter::Parse("0x0ff0-0x1010");
	EXPECT_TRUE(by_range.Matches(0x99, ranges)); // 0x1000 is inside the range.
	EXPECT_FALSE(by_range.Matches(0x99, std::vector<TestRange> {{0x1100, 0x10}}));
	EXPECT_FALSE(by_range.Matches(
	    0x99, std::vector<TestRange> {{0x1010, 0x10}})); // hi is exclusive.

	const auto either = BufferProbe::Filter::Parse("0x2a,0x7000-0x7100");
	EXPECT_TRUE(either.Matches(0x2a, std::vector<TestRange> {}));
	EXPECT_TRUE(either.Matches(0x99, std::vector<TestRange> {{0x7050, 0x10}}));
	EXPECT_FALSE(either.Matches(0x99, ranges));

	// A set but unparsable filter matches nothing, rather than silently probing everything.
	const auto garbage = BufferProbe::Filter::Parse("garbage");
	EXPECT_TRUE(garbage.Active());
	EXPECT_FALSE(garbage.Matches(0x2a, ranges));
}

TEST(BufferProbe, LimiterCapsLinesAndSummarises) {
	BufferProbe::Limiter limiter;
	uint32_t             printed = 0;
	for (uint32_t i = 0; i < 1000; i++) {
		const bool mismatch = i % 2 == 0;
		if (limiter.OnDispatch(mismatch, mismatch)) printed++;
		EXPECT_EQ(limiter.SummaryDue(), (i + 1) % BufferProbe::SummaryInterval == 0);
	}
	// The first 40 mismatches plus the two clean dispatches among the first five probes.
	EXPECT_EQ(printed, BufferProbe::MaxMismatchPrints + 2u);
	EXPECT_EQ(limiter.Printed(), BufferProbe::MaxMismatchPrints);
	EXPECT_EQ(limiter.Mismatches(), 500u);
	EXPECT_EQ(limiter.Dispatches(), 1000u);
	EXPECT_NE(limiter.Summary().find("probed_dispatches=1000 mismatching=500 unexpected=500"),
	          std::string::npos);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
