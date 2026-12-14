# Build and test on Windows x64

The build, background tests and packaging can run without opening a Blender
window. Reserve a desktop for the separate interactive checks. People
installing a tested zip need only Blender.

## Build PC

1. Use Blender 5.3 for Windows x64 with its bundled Python, CMake 3.24 or
   newer and Visual Studio 2022 or later, Community or Build Tools. Select
   **Desktop development with C++**, including the MSVC x64/x86 tools and
   the Windows SDK. Use an English language pack for the build tools.
   `scripts\build_native.bat` finds the newest installed Visual Studio with
   these tools through `vswhere` and uses the CMake generator for it. Visual
   Studio 2026 needs CMake 4.2 or newer. If the script cannot find a
   suitable Visual Studio, or CMake is too old for it, it says so and stops.
   After installing a newer Visual Studio, delete `build\native` once so
   CMake can switch generators.
   Last tested with Blender 5.3.1, MSVC 14.44 and CMake 4.4.4 (VS 2022), and
   with Blender 5.3.0, MSVC 14.51 and CMake 4.4.4 (VS 2026).
2. Open the **x64 Native Tools Command Prompt** for that Visual Studio
   version. Packaging uses its `dumpbin`. Change to the root
   of a fresh DesignBlender checkout. Use a short folder name. Close Blender
   instances using this checkout's DLL before rebuilding. The first build
   downloads Eigen. For portable CMake, prepend its `bin` directory **after**
   opening the developer prompt, e.g. `set "PATH=C:\tools\cmake\bin;%PATH%"`.
   Check `where cmake` and `where ctest` in that prompt.

### Private profile

Run these lines in the same x64 developer prompt before the build, or in
a fresh Command Prompt for the clean-PC check. Stop if `mkdir` fails.
Adjust `BLENDER` for a custom install.
This also isolates the initial Python probe and the packaging process. The
test workers and the zip installation check create their own profiles.

```bat
set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
set "DB_RUN=%TEMP%\designblender-%RANDOM%-%RANDOM%"
mkdir "%DB_RUN%"
set "TMP=%DB_RUN%"
set "TEMP=%DB_RUN%"
set "TMPDIR=%DB_RUN%"
set "BLENDER_USER_CONFIG="
set "BLENDER_USER_DATAFILES="
set "BLENDER_USER_SCRIPTS="
set "BLENDER_USER_EXTENSIONS="
set "BLENDER_USER_RESOURCES=%DB_RUN%\profile"
set "XDG_CACHE_HOME=%DB_RUN%\cache"
```

Once all commands have finished, remove the temporary folder named by
`%DB_RUN%` and close the prompt to discard the environment changes.

### Build, background tests and package

Run each command separately, in order. Stop on a failure.

```bat
scripts\build_native.bat
ctest --test-dir build/native -C Release --output-on-failure --no-tests=error
set "DESIGNBLENDER_TEST_JOBS=2"
scripts\test.bat
scripts\package.bat
```

Expect `designblender\solver\bin\designblender_solver.dll`, nine passing
native tests and a `PASSED` summary with zero failed jobs. The Windows
launcher uses Blender's bundled NumPy for core tests. Review every skip.
Two shell tests require Unix. The optional elastic, layer and steam
comparisons need separate reference builds and currently look for Mac
`.dylib` files. A skip for a missing solver or native test is unexpected.
To repeat a file, run
`scripts\test.bat tests\blender\test_solver.py`.

Packaging rebuilds, reruns the native tests, checks the x64 DLL with
`dumpbin` and tests the zip in a fresh profile. Expect `Starter T-shirt` with
zero gap, a second `Add T-shirt` run at the default spacing with gravity on,
a positive `mean front Y` for the exported T-shirt, `PACKAGE SMOKE PASSED`,
then `Package passed` and
`dist\designblender-0.1.0-windows-x64.zip`. The version comes from the manifest.
Keep the output for the [Mac comparison](PACKAGING.md#compare-the-drape).

### Interactive tests

Run `scripts\test_ui.bat` separately when the desktop is available. Leave
the Blender window alone while the tests send mouse and keyboard events.
The launcher uses a temporary profile to protect **Recover Last Session**.
An uncaught Python startup error makes Blender exit with code 1. On failure
the launcher prints the path to the saved `build\ui-*.log`. On success
expect `UI TESTS PASSED`, a zero exit code and no leftover log. The private
profile is removed in either case.

## Clean PC

Use the same Blender version on a PC without build tools. Copy the zip,
`scripts\check_package.py` and `tests\package\smoke.py`, keeping the folder
layout. In Command Prompt, set up the [private profile](#private-profile)
above and run this command from the common parent folder.

```bat
"%BLENDER%" -b --factory-startup --python-exit-code 1 --python scripts\check_package.py -- windows-x64 dist\designblender-0.1.0-windows-x64.zip
```

The checker runs `tests\package\smoke.py` against the installed extension.
Expect the same garment checks and a clean exit. Then follow the README's
[Install from Disk](../README.md#install-from-disk) steps and
[drape a T-shirt on the test form](../README.md#try-it-on-a-simple-form).
Inspect the sleeves, neckline and seams and run **Checks > Check Garment**.
Save the drape and note the folds as seen from **+Y** (**Ctrl+Numpad 1**).
Use **File > Export > Sansar Garment (.glb)**. Set
**Garment Faces** to **+Y** for this form. The default **-Y** turns the
shirt backward. In an empty scene, use **File > Import > glTF 2.0** to
open the saved GLB. From **+Y**, check that the neckline and folds match
the same view of the drape.
Record the Windows and Blender versions, test output and any install prompts.
