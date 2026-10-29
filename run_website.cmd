@echo off
setlocal

rem Double-click this file, or run it from a terminal, to start the website.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_website.ps1"

if errorlevel 1 (
    echo.
    echo The website could not be started. See the message above.
    pause
)

