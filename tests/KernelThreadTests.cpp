#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "common/timer.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

namespace LibKernel = Libs::LibKernel;

void* KYTY_SYSV_ABI ReturnNull(void*) {
	return nullptr;
}

TEST(KernelThread, SleepEndsAtItsDeadline) {
	const auto start = Common::SteadyNs();
	EXPECT_EQ(LibKernel::KernelUsleep(1000000), 0);
	const auto elapsed = Common::SteadyNs() - start;
	EXPECT_GE(elapsed, 1000000000u);
	EXPECT_LT(elapsed, 1004000000u);
}

TEST(KernelThread, PosixSoloschedAttributeRoundTrips) {
	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	int solosched = 0;
	EXPECT_EQ(Libs::Posix::pthread_attr_setsolosched_np(&attr, 1), 0);
	EXPECT_EQ(LibKernel::PthreadAttrGetsolosched(&attr, &solosched), 0);
	EXPECT_EQ(solosched, 1);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
}

TEST(KernelThread, PosixCancelTypeRoundTrips) {
	int old_type = 0;
	ASSERT_EQ(Libs::Posix::pthread_setcanceltype(2, &old_type), 0);
	EXPECT_EQ(old_type, 0);
	ASSERT_EQ(Libs::Posix::pthread_setcanceltype(0, &old_type), 0);
	EXPECT_EQ(old_type, 2);
}

TEST(KernelThread, PosixCancelTypeRejectsUnknownValues) {
	int old_type = 7;
	EXPECT_EQ(Libs::Posix::pthread_setcanceltype(1, &old_type), Libs::Posix::POSIX_EINVAL);
	EXPECT_EQ(old_type, 7);
}

TEST(KernelThread, ThreadsWithoutACpuSetTakeTheCreatorsCpus) {
	LibKernel::KernelCpumask mask = 0;
	EXPECT_EQ(LibKernel::PthreadGetaffinity(LibKernel::PthreadSelf(), &mask), 0);
	EXPECT_EQ(mask, 0x1fffu);

	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	EXPECT_EQ(LibKernel::PthreadAttrGetaffinity(&attr, &mask), 0);
	EXPECT_EQ(mask, ~LibKernel::KernelCpumask {0});

	ASSERT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x24), 0);
	const auto child_affinity = [&mask](const LibKernel::PthreadAttr* child_attr) {
		LibKernel::Pthread thread = nullptr;
		EXPECT_EQ(LibKernel::PthreadCreate(&thread, child_attr, ReturnNull, nullptr, "Affinity"), 0);
		EXPECT_EQ(LibKernel::PthreadGetaffinity(thread, &mask), 0);
		EXPECT_EQ(LibKernel::PthreadJoin(thread, nullptr), 0);
		return mask;
	};
	EXPECT_EQ(child_affinity(&attr), 0x24u);
	EXPECT_EQ(child_affinity(nullptr), 0x24u);
	ASSERT_EQ(LibKernel::PthreadAttrSetaffinity(&attr, 0x3), 0);
	EXPECT_EQ(child_affinity(&attr), 0x3u);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
	EXPECT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x1fff), 0);
}

struct SelfQuery {
	LibKernel::PthreadKey  key    = 0;
	LibKernel::PthreadAttr attr   = nullptr;
	int                    result = -1;
};

void KYTY_SYSV_ABI QuerySelfInDestructor(void* arg) {
	auto* query   = static_cast<SelfQuery*>(arg);
	query->result = LibKernel::PthreadAttrGet(LibKernel::PthreadSelf(), &query->attr);
}

void* KYTY_SYSV_ABI RegisterSelfQuery(void* arg) {
	LibKernel::PthreadSetspecific(static_cast<SelfQuery*>(arg)->key, arg);
	return nullptr;
}

int WaitForFinishedThread(LibKernel::Pthread thread, LibKernel::PthreadAttr* attr) {
	const auto deadline = Common::SteadyNs() + 5000000000u;
	int        result   = OK;
	while ((result = LibKernel::PthreadAttrGet(thread, attr)) == OK &&
	       Common::SteadyNs() < deadline) {
		LibKernel::KernelUsleep(1000);
	}
	return result;
}

TEST(KernelThread, FinishedThreadsHaveNoAttributes) {
	using LibKernel::KERNEL_ERROR_EINVAL;
	using LibKernel::KERNEL_ERROR_ESRCH;
	SelfQuery query;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&query.attr), OK);
	ASSERT_EQ(LibKernel::PthreadKeyCreate(&query.key, QuerySelfInDestructor), OK);
	EXPECT_EQ(LibKernel::PthreadAttrGet(LibKernel::PthreadSelf(), &query.attr), OK);

	LibKernel::Pthread thread = nullptr;
	ASSERT_EQ(LibKernel::PthreadCreate(&thread, nullptr, RegisterSelfQuery, &query, "Joinable"), OK);
	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), OK);
	EXPECT_EQ(WaitForFinishedThread(thread, &attr), KERNEL_ERROR_ESRCH);
	EXPECT_EQ(query.result, OK);
	EXPECT_EQ(LibKernel::PthreadJoin(thread, nullptr), OK);
	EXPECT_EQ(LibKernel::PthreadAttrGet(thread, &attr), KERNEL_ERROR_ESRCH);
	EXPECT_EQ(LibKernel::PthreadAttrGet(thread, nullptr), KERNEL_ERROR_EINVAL);

	ASSERT_EQ(LibKernel::PthreadAttrSetdetachstate(&attr, 1), OK);
	ASSERT_EQ(LibKernel::PthreadCreate(&thread, &attr, ReturnNull, nullptr, "Detached"), OK);
	EXPECT_EQ(WaitForFinishedThread(thread, &query.attr), KERNEL_ERROR_ESRCH);

	EXPECT_EQ(LibKernel::PthreadKeyDelete(query.key), OK);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), OK);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&query.attr), OK);
}

struct Broadcast {
	LibKernel::PthreadMutex mutex   = nullptr;
	LibKernel::PthreadCond  cond    = nullptr;
	int                     waiting = 0;
	std::atomic_int         woken   = 0;
};

void* KYTY_SYSV_ABI WaitForBroadcast(void* arg) {
	auto* broadcast = static_cast<Broadcast*>(arg);
	LibKernel::PthreadMutexLock(&broadcast->mutex);
	broadcast->waiting++;
	LibKernel::PthreadCondWait(&broadcast->cond, &broadcast->mutex);
	LibKernel::PthreadMutexUnlock(&broadcast->mutex);
	broadcast->woken++;
	return nullptr;
}

std::vector<std::unique_ptr<uint8_t[]>> OverwriteFreedMemory() {
	std::vector<std::unique_ptr<uint8_t[]>> blocks;
	for (size_t size = 320; size <= 448; size += 16) {
		for (int i = 0; i < 128; i++) {
			blocks.push_back(std::make_unique<uint8_t[]>(size));
			std::memset(blocks.back().get(), 0xff, size);
		}
	}
	return blocks;
}

TEST(KernelThread, AConditionCanBeDestroyedRightAfterABroadcast) {
	constexpr int THREADS   = 32;
	auto*         broadcast = new Broadcast;
	ASSERT_EQ(LibKernel::PthreadMutexInit(&broadcast->mutex, nullptr, nullptr), 0);
	ASSERT_EQ(LibKernel::PthreadCondInit(&broadcast->cond, nullptr, nullptr), 0);

	std::array<LibKernel::Pthread, THREADS> threads {};
	for (auto& thread: threads) {
		ASSERT_EQ(LibKernel::PthreadCreate(&thread, nullptr, WaitForBroadcast, broadcast, "Waiter"), 0);
	}
	LibKernel::PthreadMutexLock(&broadcast->mutex);
	while (broadcast->waiting != THREADS) {
		LibKernel::PthreadMutexUnlock(&broadcast->mutex);
		std::this_thread::yield();
		LibKernel::PthreadMutexLock(&broadcast->mutex);
	}
	EXPECT_EQ(LibKernel::PthreadCondBroadcast(&broadcast->cond), 0);
	EXPECT_EQ(LibKernel::PthreadCondDestroy(&broadcast->cond), 0);
	const auto blocks = OverwriteFreedMemory();
	LibKernel::PthreadMutexUnlock(&broadcast->mutex);

	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
	while (broadcast->woken != THREADS && std::chrono::steady_clock::now() < deadline) {
		std::this_thread::yield();
	}
	ASSERT_EQ(broadcast->woken, THREADS);

	for (auto* thread: threads) {
		EXPECT_EQ(LibKernel::PthreadJoin(thread, nullptr), 0);
	}
	EXPECT_EQ(LibKernel::PthreadMutexDestroy(&broadcast->mutex), 0);
	delete broadcast;
}

} // namespace

int main(int argc, char** argv) {
	Common::InitializeThreads();
	Common::Subsystems subsystems;
	subsystems.Initialize<Config::Lifecycle>();
	subsystems.Initialize<Log::Lifecycle>();
	// Guest threads allocate their TLS in guest memory.
	subsystems.Initialize<LibKernel::Memory::Lifecycle>();
	LibKernel::Initialize();
	LibKernel::PthreadInitSelfForMainThread();
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
