@echo off
rem SPDX-License-Identifier: Apache-2.0
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined BLENDER set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
rem Blender writes quit.blend on exit. Keep it out of Recover Last Session.
:choose_run
set "RUN=%CD%\build\ui-%RANDOM%-%RANDOM%"
set "LOG=%RUN%.log"
if exist "%LOG%" goto choose_run
mkdir "%RUN%" || exit /b 1
set "TMPDIR=%RUN%"
set "TMP=%RUN%"
set "TEMP=%RUN%"
set "BLENDER_USER_CONFIG="
set "BLENDER_USER_SCRIPTS="
set "BLENDER_USER_DATAFILES="
set "BLENDER_USER_EXTENSIONS="
set "BLENDER_USER_RESOURCES=%RUN%\profile"
set "XDG_CACHE_HOME=%RUN%\cache"
call :run
set "RESULT=%ERRORLEVEL%"
rmdir /s /q "%RUN%"
if "%RESULT%"=="0" (
    del /q "%LOG%"
) else (
    echo UI test log saved to "%LOG%"
)
exit /b %RESULT%

:run
call "%BLENDER%" --factory-startup --enable-event-simulate --no-window-focus -p 50 50 1400 900 --python-exit-code 1 --python tests/ui/run.py > "%LOG%" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%LOG%"
if not "%RESULT%"=="0" exit /b 1
findstr /b /c:"Traceback" "%LOG%" >nul && exit /b 1
findstr /b /c:"UI TESTS PASSED" "%LOG%" >nul || exit /b 1
exit /b 0
