@echo off
chcp 936 >nul
title 关闭 AI 校对服务
echo.
echo   正在关闭本机的 AI 校对模型（llama-server）...
taskkill /F /IM llama-server.exe >nul 2>nul
if errorlevel 1 (
  echo   没有正在运行的校对服务。
) else (
  echo   已关闭，显存已释放。
)
echo.
echo   下次在网页里勾选「AI 校对」，会自动重新启动。
echo.
pause