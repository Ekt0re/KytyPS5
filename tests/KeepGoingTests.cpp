#include "common/assert.h"
#include "common/boundedUseLedger.h"

#include <gtest/gtest.h>

#include <csetjmp>
#include <cstring>

namespace {

// The same shape as the pipeline's failure record: a key and a use count. The ledger itself owns
// neither a logger nor a device, so the bounds and counting are tested directly.
struct Failure {
	uint64_t hash  = 0;
	uint32_t count = 0;
};
using Ledger = Common::BoundedUseLedger<Failure, 4>;

TEST(KeepGoing, LedgerFillsToTheCapAndDropsLaterKeys) {
	Ledger ledger;
	for (uint64_t hash = 1; hash <= Ledger::Capacity; ++hash) {
		ASSERT_NE(ledger.Add(hash), nullptr) << "hash " << hash;
		EXPECT_EQ(ledger.Size(), hash);
	}
	EXPECT_EQ(ledger.Add(Ledger::Capacity + 1), nullptr);
	EXPECT_EQ(ledger.Size(), Ledger::Capacity);
	EXPECT_EQ(ledger.Find(Ledger::Capacity + 1), nullptr);
	for (uint64_t hash = 1; hash <= Ledger::Capacity; ++hash) {
		EXPECT_NE(ledger.Find(hash), nullptr);
	}
}

TEST(KeepGoing, LedgerFindsExistingKeysAtTheCapAndCountsUses) {
	Ledger ledger;
	for (uint64_t hash = 1; hash <= Ledger::Capacity; ++hash) {
		auto* entry = ledger.Add(hash);
		ASSERT_NE(entry, nullptr);
		entry->count = 1; // The call site records a first use when it adds a failure.
	}
	// A key already in the ledger is still updated when it is full; only new keys are dropped.
	EXPECT_EQ(ledger.NoteUse(2), 2u);
	EXPECT_EQ(ledger.NoteUse(2), 3u);
	EXPECT_EQ(ledger.Find(2)->count, 3u);
	EXPECT_EQ(ledger.NoteUse(1), 2u);
	EXPECT_EQ(ledger.NoteUse(Ledger::Capacity + 1), 0u);
	EXPECT_EQ(ledger.Size(), Ledger::Capacity);
}

TEST(KeepGoing, SnapshotDiagnosticBeforeLongjmp) {
	std::jmp_buf recover;
	auto*        previous = Common::g_dbg_recover;
	if (setjmp(recover) == 0) {
		Common::g_dbg_recover = &recover;
		Common::DbgExitHandler("test.cpp", 42, "shader blew up");
		FAIL() << "DbgExitHandler should longjmp when g_dbg_recover is set";
	}
	Common::g_dbg_recover = previous;

	const auto& diag = Common::LastFatalDiagnostic();
	EXPECT_STREQ(diag.text, "shader blew up");
	EXPECT_STREQ(diag.file, "test.cpp");
	EXPECT_EQ(diag.line, 42);
}

TEST(KeepGoing, RecoveryPointerClearedBeforeLongjmp) {
	std::jmp_buf recover;
	auto*        previous = Common::g_dbg_recover;
	if (setjmp(recover) == 0) {
		Common::g_dbg_recover = &recover;
		Common::DbgExitHandler("a.cpp", 1, "boom");
		FAIL() << "should not return";
	}
	EXPECT_EQ(Common::g_dbg_recover, nullptr);
	Common::g_dbg_recover = previous;
}

TEST(KeepGoing, NestedRecoveryRestoresPreviousPointer) {
	std::jmp_buf outer;
	std::jmp_buf inner;
	auto*        previous = Common::g_dbg_recover;

	ASSERT_EQ(setjmp(outer), 0);
	Common::g_dbg_recover = &outer;

	if (setjmp(inner) == 0) {
		Common::g_dbg_recover = &inner;
		Common::DbgExitHandler("inner.cpp", 7, "inner failure");
		FAIL() << "should not return";
	}
	// Inner recovery took the longjmp; caller restores outer.
	Common::g_dbg_recover = &outer;
	const auto& diag = Common::LastFatalDiagnostic();
	EXPECT_STREQ(diag.text, "inner failure");
	EXPECT_STREQ(diag.file, "inner.cpp");

	Common::g_dbg_recover = previous;
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
