@echo off
setlocal
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%PATH%"
chcp 936 >nul
cd /d "%~dp0"
set "PATH=%~dp0venv\Lib\site-packages\nvidia\cublas\bin;%~dp0venv\Lib\site-packages\nvidia\cudnn\bin;%~dp0venv\Lib\site-packages\nvidia\cuda_nvrtc\bin;%PATH%"
set "GRADIO_ANALYTICS_ENABLED=False"
set "NO_BROWSER="
title 语音转文字 - 本机版

rem ---- 如果服务已经在跑，直接打开页面，不再抢占端口 ----
powershell -NoProfile -Command "try{$r=Invoke-WebRequest 'http://127.0.0.1:7860' -TimeoutSec 3 -UseBasicParsing;if($r.StatusCode -eq 200){exit 0}else{exit 1}}catch{exit 1}"
if %errorlevel%==0 (
  echo.
  echo   服务已经在运行，正在打开页面...
  start "" http://127.0.0.1:7860
  timeout /t 2 >nul
  exit /b
)

echo.
echo   ============================================
echo     语音转文字（视频 / 音频 转 文字稿 + 字幕）
echo   ============================================
echo.
echo   浏览器会自动打开： http://127.0.0.1:7860
echo   首次识别要加载模型，稍等几秒
echo   用完直接关掉这个黑窗口即结束
echo.

"%~dp0venv\Scripts\python.exe" "%~dp0webui.py"

if errorlevel 1 (
  echo.
  echo   启动失败。若提示端口被占用，说明已有另一个窗口在跑，
  echo   或端口被其他程序占用，可先关掉旧窗口再试。
)
echo.
echo   服务已停止。
pause
