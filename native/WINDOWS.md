# Build and test on Windows x64

Use a 64-bit Windows PC with a desktop. These steps still need their first
run on Windows. People installing a tested zip need only Blender.

## Build PC

1. Install Blender 5.3.1 for Windows x64 with its bundled Python, CMake 3.24
   or newer (add it to PATH), and Visual Studio 2022 Build Tools. Select
   **Desktop development with C++**, including MSVC v143 x64/x86 tools and
   the Windows SDK. Use an English language pack for the build tools.
2. Open **x64 Native Tools Command Prompt for VS 2022**. Change to the root
   of a fresh DesignBlender checkout. Use a short folder name. Close Blender
   instances using this checkout's DLL before rebuilding. The first build
   downloads Eigen. If Blender is outside its usual folder, set the
   `BLENDER` environment variable to the full name of `blender.exe`.
3. Run these commands in order. Stop on a failure. Leave the Blender window
   alone while the last test sends mouse and keyboard events. Its launcher
   uses a private temporary folder and profile to protect **Recover Last Session**.

```bat
scripts\build_native.bat
ctest --test-dir build/native -C Release --output-on-failure --no-tests=error
scripts\test.bat
scripts\test_ui.bat
scripts\package.bat
```

Expect `designblender\solver\bin\designblender_solver.dll`, nine passing
native tests, a `PASSED` summary with zero failed jobs and `UI TESTS PASSED`.
Check any skipped tests. To repeat a file, run
`scripts\test.bat tests\blender\test_solver.py`.

Packaging rebuilds, reruns the native tests, checks the x64 DLL with
`dumpbin` and tests the zip in a fresh profile. Expect `Starter T-shirt` with
zero gap, a second `Add T-shirt` run at the default spacing with gravity on,
`PACKAGE SMOKE PASSED`, then `Package passed` and
`dist\designblender-0.1.0-windows-x64.zip`. The version comes from the manifest.
Keep the output for the [Mac comparison](PACKAGING.md#compare-the-drape).

## Clean PC

Install only Blender 5.3.1. Copy the zip and the two Python files below,
keeping the folder layout. In Command Prompt, from their common parent, run

```bat
set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
"%BLENDER%" -b --factory-startup --python-exit-code 1 --python scripts\check_package.py -- windows-x64 dist\designblender-0.1.0-windows-x64.zip
```

The checker runs `tests\package\smoke.py` against the installed extension.
Expect the same garment checks and a clean exit. Then use **Edit > Preferences
> Get Extensions > menu > Install from Disk** to install the zip normally.
Enable DesignBlender and try **Starters > T-shirt > Add** and **Simulate**
on a fitting body. Inspect the sleeves, neckline and seams and run **Checks**.
Record the Windows and Blender versions, test output and any install prompts.
