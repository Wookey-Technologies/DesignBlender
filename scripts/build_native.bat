@echo off
rem SPDX-License-Identifier: Apache-2.0
rem Builds the solver with the newest Visual Studio 2022 or later that has the
rem C++ x64 tools. Run it in that version's x64 Native Tools Command Prompt;
rem package.bat also needs the prompt's dumpbin.
setlocal
cd /d "%~dp0.." || exit /b 1

if not defined VSWHERE set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vswhere
where cmake >nul 2>nul || goto no_cmake

set "VS_VERSION="
set "VS_PATH="
for /f "usebackq delims=" %%v in (`call "%VSWHERE%" -latest -products * -version 17.0 -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion`) do set "VS_VERSION=%%v"
for /f "usebackq delims=" %%p in (`call "%VSWHERE%" -latest -products * -version 17.0 -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_PATH=%%p"
if not defined VS_VERSION goto no_vs
if not defined VS_PATH goto no_vs
for /f "tokens=1 delims=." %%m in ("%VS_VERSION%") do set "VS_MAJOR=%%m"

rem CMake names its generators "Visual Studio <major> <year>".
set "GENERATOR="
for /f "tokens=1-4 delims=* " %%a in ('cmake --help ^| findstr /b /r /c:"[* ] Visual Studio [1-9][0-9]* "') do (
  if "%%a %%b %%c"=="Visual Studio %VS_MAJOR%" set "GENERATOR=Visual Studio %%c %%d"
)
if not defined GENERATOR goto old_cmake

echo Using %GENERATOR% (%VS_VERSION%) at %VS_PATH%
cmake -S native -B build/native -G "%GENERATOR%" -A x64 "-DCMAKE_GENERATOR_INSTANCE=%VS_PATH%" -DCMAKE_COMPILE_WARNING_AS_ERROR=ON || exit /b 1
cmake --build build/native --config Release --parallel 2 || exit /b 1
if not exist designblender\solver\bin mkdir designblender\solver\bin
copy /y build\native\Release\designblender_solver.dll designblender\solver\bin\designblender_solver.dll || exit /b 1
exit /b 0

:no_vswhere
echo build_native: vswhere.exe not found at "%VSWHERE%". Install Visual Studio 2022 or later with "Desktop development with C++". 1>&2
exit /b 1

:no_cmake
echo build_native: cmake is not on PATH. Install CMake 3.24 or newer and add its bin folder to PATH. 1>&2
exit /b 1

:no_vs
echo build_native: no Visual Studio 2022 or later with the C++ x64 build tools was found. In the Visual Studio Installer, add "Desktop development with C++" with MSVC x64/x86 tools and the Windows SDK. 1>&2
exit /b 1

:old_cmake
for /f "tokens=3" %%v in ('cmake --version') do if not defined CMAKE_VERSION set "CMAKE_VERSION=%%v"
echo build_native: CMake %CMAKE_VERSION% has no generator for Visual Studio %VS_MAJOR% (%VS_VERSION%). Install a newer CMake. 1>&2
exit /b 1
