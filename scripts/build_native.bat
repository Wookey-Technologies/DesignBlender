@echo off
rem SPDX-License-Identifier: Apache-2.0
rem Run in an x64 Native Tools Command Prompt for VS 2022.
setlocal
cd /d "%~dp0.." || exit /b 1
cmake -S native -B build/native -G "Visual Studio 17 2022" -A x64 -DCMAKE_COMPILE_WARNING_AS_ERROR=ON || exit /b 1
cmake --build build/native --config Release --parallel 2 || exit /b 1
if not exist designblender\solver\bin mkdir designblender\solver\bin
copy /y build\native\Release\designblender_solver.dll designblender\solver\bin\designblender_solver.dll || exit /b 1
