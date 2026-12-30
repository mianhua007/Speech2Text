@echo off
setlocal
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%PATH%"
chcp 936 >nul
cd /d "%~dp0"
title 语音转文字 - 命令行批量
echo.
echo   把视频或音频文件拖到这个黑窗口上，按回车即可批量转换。
echo   也可以在这里直接粘贴文件路径（多个用空格隔开，或写文件夹）。
echo.
set /p "TARGET=请输入文件或文件夹路径："
if "%TARGET%"=="" goto :eof
"%~dp0venv\Scripts\python.exe" "%~dp0cli.py" %TARGET%
echo.
pause