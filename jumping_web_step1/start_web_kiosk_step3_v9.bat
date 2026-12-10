@echo off
REM Standing Long Jump Web Kiosk - step3 v9 shutdown flag fix
REM English only to avoid encoding problems in Windows CMD.
setlocal

set "WEB_ROOT=%~dp0"
if "%WEB_ROOT:~-1%"=="\" set "WEB_ROOT=%WEB_ROOT:~0,-1%"
for %%I in ("%WEB_ROOT%\..") do set "SYSTEM_ROOT=%%~fI"
set "PYTHON_EXE=%SYSTEM_ROOT%\.venv\Scripts\python.exe"
set "PORT=8765"

echo.
echo [1/5] Close old project web/analyzer processes...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%PORT%" ^| findstr "LISTENING"') do (
    echo Killing old process PID %%a
    taskkill /PID %%a /F >nul 2>nul
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "$root='%SYSTEM_ROOT%'; Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -and $_.CommandLine.Contains($root) -and ($_.CommandLine.Contains('uvicorn web_backend.app:app') -or $_.CommandLine.Contains('analyzer_service.py')) } | ForEach-Object { Write-Host ('Killing stale project process PID=' + $_.ProcessId + ' ' + $_.Name); try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {} }"

timeout /t 1 /nobreak >nul

echo.
echo [2/5] Remove old shutdown flag...
if exist "%SYSTEM_ROOT%\shutdown.flag" (
    del /F /Q "%SYSTEM_ROOT%\shutdown.flag"
    echo Removed shutdown.flag
) else (
    echo No shutdown.flag found
)

echo.
echo [3/5] Set project root...
set "JUMPING_SYSTEM_ROOT=%SYSTEM_ROOT%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
cd /d "%WEB_ROOT%"

if not exist "%WEB_ROOT%\web_backend\app.py" (
    echo ERROR: Cannot find %WEB_ROOT%\web_backend\app.py
    pause
    exit /b 1
)

if not exist "%PYTHON_EXE%" (
    echo Local Python environment was not found.
    echo Creating/installing dependencies now. This can take several minutes...
    echo.
    call "%WEB_ROOT%\install_web_requirements.bat"
)

if not exist "%PYTHON_EXE%" (
    echo ERROR: Cannot find local Python after install:
    echo %PYTHON_EXE%
    pause
    exit /b 1
)

echo.
echo [4/5] Open browser...
start "" "http://127.0.0.1:%PORT%"

echo.
echo [5/5] Start web backend...
echo URL: http://127.0.0.1:%PORT%
echo Press Ctrl+C to stop.
echo.

"%PYTHON_EXE%" -m uvicorn web_backend.app:app --host 127.0.0.1 --port %PORT%

pause
