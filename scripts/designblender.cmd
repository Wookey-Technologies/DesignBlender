@echo off
rem SPDX-License-Identifier: Apache-2.0
setlocal
if not defined BLENDER (
    set "BLENDER=blender.exe"
    for %%D in ("%ProgramFiles%" "%LocalAppData%\Programs") do (
        if exist "%%~D\Blender Foundation\Blender 5.3\blender.exe" set "BLENDER=%%~D\Blender Foundation\Blender 5.3\blender.exe"
    )
)
set "startup="
if exist "%~dp0..\designblender\api.py" set "startup=--factory-startup"
rem cmd.exe cannot pass an extra file descriptor to Blender's Python.
set "reply=%TEMP%\designblender-%RANDOM%-%RANDOM%"
mkdir "%reply%" || exit /b 3
set "DESIGNBLENDER_CLI_OUTPUT=%reply%\result.txt"
"%BLENDER%" -b %startup% --disable-autoexec --python-exit-code 3 -P "%~dp0designblender_cli.py" -- %* 1>&2
set "status=%errorlevel%"
if not exist "%DESIGNBLENDER_CLI_OUTPUT%" (
    rmdir "%reply%"
    exit /b 3
)
type "%DESIGNBLENDER_CLI_OUTPUT%"
del "%DESIGNBLENDER_CLI_OUTPUT%"
rmdir "%reply%"
exit /b %status%
