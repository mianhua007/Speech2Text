@echo off
chcp 936 >nul
setlocal
title 停止听写台
echo.
echo   正在停止听写台...
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*webui.py*' -and $_.CommandLine -like '*Speech2Text*' }); if ($p.Count -gt 0) { foreach ($x in $p) { taskkill /F /T /PID $x.ProcessId *> $null }; Write-Host ('  已关闭听写台（' + $p.Count + ' 个进程）') } else { Write-Host '  听写台没有在运行' }; $q = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'llama-server.exe' -and $_.CommandLine -like '*Speech2Text*' }); if ($q.Count -gt 0) { foreach ($x in $q) { taskkill /F /PID $x.ProcessId *> $null }; Write-Host ('  已关闭 AI 校对服务（' + $q.Count + ' 个进程），显存已释放') } else { Write-Host '  AI 校对服务本来就没有开' }"
echo.
echo   还占着的显存：
where nvidia-smi >nul 2>nul
if %errorlevel%==0 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo.
echo   按任意键关闭本窗口。
pause >nul