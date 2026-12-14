@echo off
rem SPDX-License-Identifier: Apache-2.0
setlocal
if not defined BLENDER (
    set "BLENDER=blender.exe"
    for %%D in ("%ProgramFiles%" "%LocalAppData%\Programs") do (
        for /d %%V in ("%%~D\Blender Foundation\Blender *") do (
            if exist "%%~V\blender.exe" set "BLENDER=%%~V\blender.exe"
        )
    )
)
if exist "%BLENDER%" goto found
where "%BLENDER%" >nul 2>nul && goto found
echo Cannot find Blender. Set BLENDER to its executable.>&2
exit /b 3
:found
set "startup="
if exist "%~dp0..\designblender\api.py" set "startup=--factory-startup"
rem cmd.exe cannot pass an extra file descriptor to Blender's Python.
rem Launchers started in the same second get the same %RANDOM% sequence,
rem so take the next name when another launcher has this one.
set /a tries=0
:reply
set /a tries+=1
set "reply=%TEMP%\designblender-%RANDOM%-%RANDOM%"
mkdir "%reply%" 2>nul && goto run
if %tries% lss 100 goto reply
echo Cannot make a folder in %TEMP%.>&2
exit /b 3
:run
set "DESIGNBLENDER_CLI_OUTPUT=%reply%\result.txt"
rem Detect the caller's console before sending Blender's startup log to stderr.
set "DESIGNBLENDER_CLI_TTY="
powershell.exe -NoProfile -NonInteractive -Command "if ([Console]::IsOutputRedirected) { exit 1 }" 2>nul && set "DESIGNBLENDER_CLI_TTY=1"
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
