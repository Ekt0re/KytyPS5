#include "loader/titlePatches.h"

#include "common/virtualMemory.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace Loader::TitlePatches {

namespace {

struct BytePatch {
	uint64_t             offset; // from the main program's base (eboot va)
	std::vector<uint8_t> original;
	std::vector<uint8_t> replacement;
};

struct TitlePatch {
	const char*            name; // KYTY_GAME_PATCH_<name>
	const char*            title_id;
	const char*            app_ver;
	bool                   default_on;
	const char*            what;
	std::vector<BytePatch> bytes;
};

// GTA VI (PPSA38500) 01.002.001.
const std::vector<TitlePatch>& Patches() {
	static const std::vector<TitlePatch> patches = {
	    // Render init (0x85434b0) sets the global async-compute switch (byte 0xE7BBB11) to 1 with
	    // `mov al,1` at 0x8543a19; nothing else writes it. 46 functions branch on it and take
	    // their same-queue path when it is 0, as with the SafeMode preset: no SubmitAcb, no
	    // cross-queue fences (AcbWaitRegMem/DcbWaitRegMem), no virtual-timeline waits.
	    {"NO_ASYNC",
	     "PPSA38500",
	     "01.002.001",
	     false,
	     "async compute off (global 0xE7BBB11 = 0): every pass on the graphics queue",
	     {{0x8543a19, {0xb0, 0x01, 0x31, 0xc9}, {0xb0, 0x00, 0x31, 0xc9}}}},
	};
	return patches;
}

// -1: not set, 0: off, 1: on.
int EnvSwitch(const char* name) {
	const std::string variable = std::string("KYTY_GAME_PATCH_") + name;
	const char*       value    = std::getenv(variable.c_str());
	if (value == nullptr || value[0] == '\0') {
		return -1;
	}
	return value[0] == '0' ? 0 : 1;
}

} // namespace

void Apply(Program* main_program) {
	if (main_program == nullptr || main_program->base_vaddr == 0) {
		return;
	}
	std::string title_id;
	std::string app_ver;
	if (!SystemContentParamSfoGetString("TITLE_ID", &title_id) ||
	    !SystemContentParamSfoGetString("APP_VER", &app_ver)) {
		return;
	}
	for (const auto& patch: Patches()) {
		if (title_id != patch.title_id || app_ver != patch.app_ver) {
			continue;
		}
		const int  env = EnvSwitch(patch.name);
		const bool on  = env < 0 ? patch.default_on : env == 1;
		if (!on) {
			std::printf("Title patch %s (%s %s): off (KYTY_GAME_PATCH_%s=1 turns it on)\n",
			            patch.name, patch.title_id, patch.app_ver, patch.name);
			continue;
		}
		bool matches = true;
		for (const auto& bytes: patch.bytes) {
			const auto* code =
			    reinterpret_cast<const uint8_t*>(main_program->base_vaddr + bytes.offset);
			if (bytes.original.size() != bytes.replacement.size() ||
			    std::memcmp(code, bytes.original.data(), bytes.original.size()) != 0) {
				matches = false;
				break;
			}
		}
		if (!matches) {
			std::printf("Title patch %s: original bytes differ, not applied\n", patch.name);
			continue;
		}
		for (const auto& bytes: patch.bytes) {
			const auto address = main_program->base_vaddr + bytes.offset;
			std::memcpy(reinterpret_cast<void*>(address), bytes.replacement.data(),
			            bytes.replacement.size());
			(void)Common::VirtualMemory::FlushInstructionCache(address, bytes.replacement.size());
		}
		std::printf("Title patch %s applied: %s\n", patch.name, patch.what);
	}
	std::fflush(stdout);
}

} // namespace Loader::TitlePatches
