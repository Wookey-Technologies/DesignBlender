@echo off
rem SPDX-License-Identifier: Apache-2.0
rem Run the same test scheduler as test.sh with Blender's Python.
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined BLENDER set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
if not defined DESIGNBLENDER_TEST_JOBS set "DESIGNBLENDER_TEST_JOBS=2"
set "PYTHONUTF8=1"
rem Keep the standalone core worker on Blender's bundled packages, including NumPy.
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
if not exist build mkdir build
set "LOG=build\python-%RANDOM%-%RANDOM%.log"
call "%BLENDER%" -b --factory-startup -t 1 --python-exit-code 1 --python-expr "import sys; print('PYTHON_PREFIX=' + sys.prefix)" > "%LOG%" 2>&1
if errorlevel 1 (
    type "%LOG%"
    exit /b 1
)
set "PY="
for /f "tokens=1,* delims==" %%K in (%LOG%) do if "%%K"=="PYTHON_PREFIX" set "PY=%%L\bin\python.exe"
if not defined PY (
    type "%LOG%"
    echo Blender did not report its Python folder
    exit /b 1
)
"%PY%" scripts\run_tests.py %* || exit /b 1
