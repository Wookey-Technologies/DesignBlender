@echo off
rem SPDX-License-Identifier: Apache-2.0
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined BLENDER set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
call scripts\build_native.bat || exit /b 1
ctest --test-dir build/native -C Release --output-on-failure --no-tests=error || exit /b 1
"%BLENDER%" -b --factory-startup --python-exit-code 1 --python scripts/package.py -- windows-x64 || exit /b 1
