@echo off

echo Long-running test process started

timeout /t 30 /nobreak >nul

echo Long-running test process completed

exit /b 0
