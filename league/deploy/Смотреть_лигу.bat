@echo off
chcp 65001 >nul
title League - live log
rem Живой журнал лиги агентов: только смотрит файл журнала, на прогоны не влияет. Закрыть окно можно в любой момент.
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $host.UI.RawUI.ForegroundColor='Green'; $f='C:\Users\serge\Claude\league_data\logs\league.log'; if(!(Test-Path $f)){New-Item -ItemType File -Force $f | Out-Null}; Write-Host 'League log. Runs at 07:05 and 19:05 BKK. Ctrl+C or close window to exit.'; Write-Host ''; Get-Content $f -Encoding UTF8 -Tail 40 -Wait"
