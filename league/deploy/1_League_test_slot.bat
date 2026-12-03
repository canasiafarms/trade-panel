@echo off
chcp 65001 >nul
rem Проверка: один прогон лиги прямо сейчас (слоты 07:05 и 19:05 BKK; в другое время слот будет помечен пропуском, это нормально)
cd /d C:\Users\serge\Claude\trade-panel
py -X utf8 -m league.run slot
echo.
echo Log: C:\Users\serge\Claude\league_data\logs\league.log
pause
