#ifndef KYTY_LOADER_TITLE_PATCHES_H_
#define KYTY_LOADER_TITLE_PATCHES_H_

namespace Loader {

struct Program;

// Built-in, title- and version-gated patches of guest code (performance work for one game build,
// like the GTA VI chunk snapshot in heldRange.h). Each patch checks TITLE_ID and APP_VER from
// param.json and the original bytes at its address; any other title, version or byte content
// leaves the program unchanged. KYTY_GAME_PATCH_<NAME>=1 turns an opt-in patch on, =0 turns a
// default-on patch off. Called once, after the main program is relocated and before it runs.
namespace TitlePatches {

void Apply(Program* main_program);

} // namespace TitlePatches

} // namespace Loader

#endif // KYTY_LOADER_TITLE_PATCHES_H_
