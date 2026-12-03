@echo off
chcp 65001 >nul
rem Лига агентов: установка Claude Code (командная строка) и вход по подписке. Запустить один раз.
echo Installing Claude Code...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://claude.ai/install.ps1 | iex"
echo.
echo Checking sign-in...
"%USERPROFILE%\.local\bin\claude.exe" -p "Reply with one word: ready" --model claude-sonnet-5-5
if errorlevel 1 (
  echo.
  echo Not signed in yet. Claude will open now: choose "Claude account with subscription",
  echo a browser opens - click Authorize. When you see the prompt, type /exit and press Enter.
  pause
  "%USERPROFILE%\.local\bin\claude.exe"
)
echo.
echo Done. If you saw "ready" above - everything is OK.
pause
