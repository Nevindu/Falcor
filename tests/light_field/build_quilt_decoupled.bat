@echo off
rem Match the Hostx86/x64 compiler recorded by this CMake build.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsx86_amd64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
"C:\packman-repo\chk\ninja\1.10.2+pipeline2996563-windows-x86_64\ninja.exe" -C build/windows-ninja-msvc -f build-Release.ninja FalcorTest PathTracer
exit /b %errorlevel%
