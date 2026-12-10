@echo off
REM Install/update dependencies into the project-local .venv.
REM Run this from the extracted project if dependencies are missing.
setlocal

set "WEB_ROOT=%~dp0"
if "%WEB_ROOT:~-1%"=="\" set "WEB_ROOT=%WEB_ROOT:~0,-1%"
for %%I in ("%WEB_ROOT%\..") do set "SYSTEM_ROOT=%%~fI"

set "VENV_DIR=%SYSTEM_ROOT%\.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"

echo.
echo Project root:
echo %SYSTEM_ROOT%
echo.

if not exist "%PYTHON_EXE%" (
    echo Local .venv was not found. Creating it now...
    py -3 -m venv "%VENV_DIR%" 2>nul
)

if not exist "%PYTHON_EXE%" (
    python -m venv "%VENV_DIR%" 2>nul
)

if not exist "%PYTHON_EXE%" (
    echo ERROR: Cannot create or find:
    echo %PYTHON_EXE%
    echo.
    echo Please install Python 3.10+ and make sure the py launcher or python is available.
    pause
    exit /b 1
)

if exist "%VENV_DIR%\pyvenv.cfg" (
    powershell -NoProfile -Command "(Get-Content '%VENV_DIR%\pyvenv.cfg') -replace 'include-system-site-packages = false','include-system-site-packages = true' | Set-Content '%VENV_DIR%\pyvenv.cfg'"
)

"%PYTHON_EXE%" -m pip install --upgrade pip setuptools wheel
"%PYTHON_EXE%" -m pip install fastapi "uvicorn[standard]" numpy pandas pillow scipy matplotlib python-multipart "numexpr>=2.10.2"
"%PYTHON_EXE%" -m pip install opencv-contrib-python
"%PYTHON_EXE%" -m pip uninstall -y torch torchvision
"%PYTHON_EXE%" -m pip install ultralytics

echo.
echo Dependencies are installed.
pause
