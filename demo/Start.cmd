@echo off
rem Prefer an activated environment, then a local environment, then PATH.
cd /d "%~dp0"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
  "%VIRTUAL_ENV%\Scripts\python.exe" app.py --browser
  goto :done
)
for %%D in (.venv .venv-m1) do if exist "..\%%D\Scripts\python.exe" (
  "..\%%D\Scripts\python.exe" app.py --browser
  goto :done
)
where python >nul 2>nul || goto :offline
python app.py --browser
:done
if not errorlevel 1 exit /b
echo Install the demo dependencies or open Offline.html for recorded results.
:offline
start "" "Offline.html"
