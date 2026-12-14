@echo off
setlocal
cd /d "%~dp0"
set "GPU=OFF"
if /i "%~1"=="cuda" set "GPU=ON"
if /i not "%~1"=="cuda" if /i not "%~1"=="cpu" (echo Usage: build.cmd cpu ^| cuda & exit /b 2)
if defined VSCMD_VER goto compile
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (echo Missing Visual Studio C++ tools & exit /b 1)
call "%VSROOT%\Common7\Tools\VsDevCmd.bat" -no_logo -host_arch=x64 -arch=x64 || exit /b 1
:compile
if "%GPU%"=="ON" (
    ".venv\Scripts\python.exe" tools\build_cuda.py
    exit /b
)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOTON_CUDA=%GPU% || exit /b 1
cmake --build build

