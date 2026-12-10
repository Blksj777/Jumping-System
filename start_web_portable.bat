@echo off
REM Portable Web launcher. Put this file in the project root and double-click it.
REM The project can be extracted to any folder.
setlocal

set "SYSTEM_ROOT=%~dp0"
if "%SYSTEM_ROOT:~-1%"=="\" set "SYSTEM_ROOT=%SYSTEM_ROOT:~0,-1%"
set "WEB_ROOT=%SYSTEM_ROOT%\jumping_web_step1"
set "START_BAT=%WEB_ROOT%\start_web_kiosk_step3_v9.bat"

if not exist "%START_BAT%" (
    echo ERROR: Cannot find:
    echo %START_BAT%
    pause
    exit /b 1
)

call "%START_BAT%"
