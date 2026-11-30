@echo off
chcp 65001 >nul
title CNC Simulator
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
if not exist ".venv\Scripts\python.exe" (
  echo [1/2] Ilk kurulum: sanal ortam olusturuluyor...
  %PY% -m venv .venv || goto :err
  echo [2/2] Paketler yukleniyor - bir kez yapilir, birkac dakika surebilir...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err
)
set "HOST=127.0.0.1"
set "OPEN_BROWSER=1"
echo Simulator baslatiliyor: http://127.0.0.1:7860  (kapatmak icin bu pencereyi kapat)
".venv\Scripts\python.exe" app.py
pause
exit /b
:err
echo.
echo HATA: Python bulunamadi ya da paket kurulumu basarisiz. Python 3.11 veya 3.12 kurulu mu?
echo python.org - kurulumda "Add python.exe to PATH" kutusunu isaretle.
pause
