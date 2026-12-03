@echo off
chcp 65001 >nul
rem Лига агентов: вход в Claude Code по подписке (один раз)
echo A browser will open. Choose your Claude account and click Authorize.
echo If asked in this window, choose "Claude account with subscription".
echo.
"%USERPROFILE%\.local\bin\claude.exe" auth login
echo.
"%USERPROFILE%\.local\bin\claude.exe" auth status
echo.
echo Done. Close this window.
pause
