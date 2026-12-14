@echo off
setlocal
if "%~1"=="" exit /b 2
set "TEMP=%~1\scratch"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsx86_amd64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
"C:\packman-repo\chk\ninja\1.10.2+pipeline2996563-windows-x86_64\ninja.exe" -C "%~dp0..\..\build\windows-ninja-msvc" -f build-Release.ninja -j 2 PathTracer FalcorTest
exit /b %errorlevel%
