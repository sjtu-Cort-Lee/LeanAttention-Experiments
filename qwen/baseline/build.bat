@echo off
setlocal
cd /d "%~dp0"
where cl.exe >nul 2>nul
if errorlevel 1 call :msvc
if errorlevel 1 exit /b 1
where nvcc.exe >nul 2>nul || exit /b 1
nvcc -D_USE_MATH_DEFINES -O3 -arch=sm_89 --use_fast_math --expt-relaxed-constexpr -std=c++17 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler=/Zc:__cplusplus -Xcompiler=/utf-8 -Ivendor/flashinfer-0.2.5/include --shared fi.cu -o fi.dll
exit /b %errorlevel%

:msvc
set "FINDER=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%FINDER%" goto missing
for /f "usebackq delims=" %%I in (`"%FINDER%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_ROOT=%%I"
if not exist "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" goto missing
call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat"
exit /b %errorlevel%

:missing
echo Install x64 MSVC Build Tools or use the x64 Native Tools prompt. 1>&2
exit /b 1
