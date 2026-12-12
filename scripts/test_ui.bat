@echo off
rem SPDX-License-Identifier: Apache-2.0
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined BLENDER set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
if not exist build mkdir build
set "LOG=build\ui-%RANDOM%-%RANDOM%.log"
"%BLENDER%" --factory-startup --enable-event-simulate --no-window-focus -p 50 50 1400 900 --python tests/ui/run.py > "%LOG%" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%LOG%"
if not "%RESULT%"=="0" exit /b 1
findstr /b /c:"Traceback" "%LOG%" >nul && exit /b 1
findstr /b /c:"UI TESTS PASSED" "%LOG%" >nul || exit /b 1
