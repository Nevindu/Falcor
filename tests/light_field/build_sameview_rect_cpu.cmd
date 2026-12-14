@echo off
setlocal
if "%~1"=="" exit /b 2
set "TEMP=%~1\scratch"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++17 /EHsc /O2 /W4 /Fe:"%~1\test_sameview_rect_builder.exe" /Fo:"%~1\scratch\test_sameview_rect_builder.obj" "%~dp0test_sameview_rect_builder.cpp"
if errorlevel 1 exit /b %errorlevel%
"%~1\test_sameview_rect_builder.exe"
exit /b %errorlevel%
