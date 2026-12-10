# Packaging

`scripts/package.sh` currently builds only `macos-arm64`. It uses the manifest's
version, builds a Release solver for macOS 13.0, stages the add-on's Python files
and that one library, and builds and validates a Blender extension zip. Native
source, build files, tests, caches and other platforms' libraries stay out.
`dist/` receives the archive only after its installation test passes.

The test sets `BLENDER_USER_RESOURCES` to a fresh temporary directory, removes
other user resource overrides and Python import paths, and uses a system-only
`PATH`. It marks a copy of the zip as quarantined to model a browser download.
Blender's extension installer installs and enables it in a local repository.
The test imports only the installed extension, uses the drafting and sewing
functions and the Simulate button's start function to fit two panels around a
body, checks closed seams and body clearance, exports through the Sansar
operator, verifies the GLB, disables the extension and requires a clean process
exit. The temporary profile and garment are then removed.

## macOS distribution check

The builder requires exactly arm64, `LC_BUILD_VERSION` macOS 13.0, no `LC_RPATH`,
and only `/usr/lib/libc++.1.dylib` and `/usr/lib/libSystem.B.dylib` as dependencies.
Those libraries ship with macOS, so the installed solver needs no developer
tools or Homebrew. It applies an ad hoc signature and runs `codesign --verify
--strict` before archiving. The installed copy must also load and simulate.
The deployment target was inspected; running on macOS 13 itself still needs a
separate machine. Current verification uses Blender 5.3.1 on macOS 26.6.2 arm64.

Ad hoc signing satisfies local code integrity, but supplies no Developer ID
or notarization ticket. `spctl --assess --type execute --verbose=2` rejects this
library. [Apple's plug-in rules](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution/)
say Gatekeeper blocks an unnotarized plug-in when it is quarantined, unless the
user explicitly approves it. A zip is a container: whether the installed
library is quarantined depends on the extraction path. The tested Blender
5.3.1 **Install from Disk** path did not propagate the zip's quarantine attribute
to the dylib, and the full garment test passed. This is not proof of a
notarized download experience or of Finder/other Blender versions. A public
release without that warning needs Developer ID signing and Apple's
notarization service; this build does neither.

## License contents

DesignBlender source remains Apache-2.0. The zip includes our LICENSE and
NOTICE, SansarClothFit's unchanged LICENSE and NOTICE, Eigen's MPL-2.0, BSD,
MINPACK, Apache and licensing README texts, and leading notices from every
Eigen header in the native compiler's dependency files (including COLAMD).
Eigen 3.4.0 is unchanged and compiled with `EIGEN_MPL2_ONLY`; NOTICE gives the
exact source archive and hash for recipients, as required for
[MPL executable distribution](https://www.mozilla.org/en-US/MPL/2.0/FAQ/#q8-i-want-to-distribute-outside-my-organization-executable-programs-or-libraries-that-i-have-compiled-from-someone-elses-unchanged-mpl-licensed-source-code-either-standalone-or-part-of-a-larger-work-what-do-i-have-to-do).
No RapidJSON, CUDA, OpenMP or other third-party runtime is linked or bundled.
Blender and its Python, NumPy and glTF exporter come from the user's Blender
installation; they are not redistributed in this zip.

## Windows and Linux packages: required work, not performed

Each platform needs its own native build, dependency audit, manifest and
installation test before it can be declared supported. Do not add platforms to
the current zip. Keep the same Python files and license bundle, and replace the
Mac library rather than including it beside another platform's library.

For **Windows x64**:

1. On Windows with Blender 5.3+, CMake 3.24+ and Visual Studio C++ build tools,
   use an x64 developer prompt and run
   `cmake -S native -B build/windows -A x64 -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`,
   then `cmake --build build/windows --config Release --parallel`. `/MT` avoids
   requiring a separate Visual C++ redistributable; retain the strict FP flags.
2. Copy `build/windows/Release/designblender_solver.dll` into the staged
   `solver/bin/`. Use `dumpbin /headers` to confirm x64 and `dumpbin /dependents`
   to require only Windows system DLLs. Resolve any additional DLL dependency
   by removing it or bundling its redistributable and license, then repeat the
   audit. Never ship debug CRT or developer-directory dependencies.
   Retain the redistributable-code notices required by the MSVC toolchain license.
3. Adapt the stage/audit code to that DLL and the actual Eigen dependency files
   (MSVC dependency tracking differs from Make's `.o.d` files); retain the
   copyrights, permissions and license texts of every compiled dependency.
   Set only `platforms = ["windows-x64"]` in the staged manifest.
4. Run `blender --command extension build --source-dir <stage>
   --output-filepath dist/designblender-0.1.0-windows-x64.zip` and
   `blender --command extension validate <zip>`. Port the temporary-profile
   verifier's macOS quarantine/PATH handling to Windows, then run the same
   installed garment smoke test. Run both full suites and repeat on a clean
   Windows machine with Blender but no developer tools before shipping.

For **Linux x64**:

1. Use an x86_64 build environment with glibc no newer than the oldest Linux
   supported by the target Blender release, Blender 5.3+, CMake 3.24+ and GCC
   with C++17 support. Run `cmake -S native -B build/linux
   -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"`, then
   `cmake --build build/linux --parallel`. Keep strict FP and avoid `-march=native`.
2. Stage `build/linux/designblender_solver.so` in `solver/bin/`. Check
   `readelf -h` for x86-64, `readelf -d` and `ldd` for only baseline system
   dependencies and no build RPATH/RUNPATH, and `readelf --version-info` for
   GLIBC symbols available on the oldest supported distro. Include GCC's
   GPLv3 license and Runtime Library Exception texts for the statically linked
   runtimes, plus their copyright notices; add these to NOTICE.
3. Adapt staging/auditing to the `.so` and actual Eigen dependency files, set
   only `platforms = ["linux-x64"]` in the staged manifest, then build
   `dist/designblender-0.1.0-linux-x64.zip` and validate it with the same Blender
   extension commands as above.
4. Port the profile verifier's macOS quarantine/PATH handling to Linux, run the
   installed garment smoke test and both full suites (a display is needed for
   UI tests), then repeat the smoke test on the oldest supported clean Linux
   distro with Blender and no compiler before shipping.

Publishing to the Blender extensions site belongs to issue #35. This task
does not upload packages or change the project's source license.
