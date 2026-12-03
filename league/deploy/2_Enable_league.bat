@echo off
chcp 65001 >nul
rem Лига агентов: прогон в 00:05 и 12:05 UTC (07:05 и 19:05 BKK) и сводка по понедельникам
schtasks /Create /TN "LeagueSlot" /XML "C:\Users\serge\Claude\trade-panel\league\deploy\LeagueSlot_task.xml" /F
schtasks /Create /TN "LeagueReport" /XML "C:\Users\serge\Claude\trade-panel\league\deploy\LeagueReport_task.xml" /F
echo.
schtasks /Query /TN LeagueSlot
schtasks /Query /TN LeagueReport
echo.
echo If you see LeagueSlot and LeagueReport above - the league is ON.
pause
