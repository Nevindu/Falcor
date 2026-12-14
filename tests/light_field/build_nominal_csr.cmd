@echo off
setlocal
if "%~1"=="" (
  echo Usage: build_nominal_csr.cmd D:\allocated-benchmark-run
  exit /b 2
)
set "TEMP=%~1\scratch"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
"C:\packman-repo\chk\cmake\3.24.1+nv3-windows-x86_64\bin\cmake.exe" --build "%~dp0..\..\build\windows-ninja-msvc" --config Release --target FalcorTest PathTracer -j 4
exit /b %errorlevel%
