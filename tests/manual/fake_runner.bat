@echo off

echo Chikasui manual runner: stdout line 1
echo Working directory: %CD%
echo Chikasui manual runner: stderr line 1 1>&2

timeout /t 2 /nobreak >nul

echo Chikasui manual runner: stdout line 2
echo Chikasui manual runner completed

exit /b 0
