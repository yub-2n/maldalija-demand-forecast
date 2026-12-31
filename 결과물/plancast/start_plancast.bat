@echo off
rem PlanCast double-click launcher (Windows): app window (desktop.py), browser if pywebview is missing
cd /d "%~dp0"
title PlanCast
set "PY="
for %%P in (python py "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe" "%ProgramData%\anaconda3\python.exe") do (
  if not defined PY (
    "%%~P" -c "import fastapi, uvicorn" >nul 2>&1 && set "PY=%%~P"
  )
)
if not defined PY (
  for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if not defined PY (
      "%%~D\python.exe" -c "import fastapi, uvicorn" >nul 2>&1 && set "PY=%%~D\python.exe"
    )
  )
)
if not defined PY (
  echo.
  echo   [ERROR] Python with the app packages was not found.
  echo   Open Anaconda Prompt or Command Prompt in this folder and run once:
  echo     python -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)
rem First run: make a desktop shortcut "PlanCast" with the app icon (once; delete data\shortcut_done.txt to make it again)
if exist "data\shortcut_done.txt" goto afterlnk
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'PlanCast.lnk')); $s.TargetPath='%~dp0start_plancast.bat'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0static\plancast.ico,0'; $s.WindowStyle=7; $s.Description='PlanCast'; $s.Save()" >nul 2>&1
if errorlevel 1 goto afterlnk
if not exist data mkdir data
echo done> "data\shortcut_done.txt"
echo   Desktop shortcut "PlanCast" was made.
:afterlnk
set "PYEXE="
for /f "usebackq delims=" %%E in (`call "%PY%" -c "import sys; print(sys.executable)"`) do set "PYEXE=%%E"
if not defined PYEXE set "PYEXE=%PY%"
"%PYEXE%" -c "import webview" >nul 2>&1
if errorlevel 1 goto browser
set "PYW=%PYEXE:python.exe=pythonw.exe%"
if not exist "%PYW%" set "PYW=%PYEXE%"
start "" "%PYW%" desktop.py %*
exit /b 0

:browser
echo.
echo   [NOTE] pywebview is not installed, so the app opens in the browser.
echo   For the app window, run once:  python -m pip install -r requirements.txt
echo   Closing this window stops the app. First start may take about 1 minute.
echo.
"%PYEXE%" server.py --open %*
pause
