@echo off
REM ARSXAI – Startdatei für Windows (mit Fehlerprotokoll)

cd /d "%~dp0"

REM --- Python pruefen ---
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo ============================================================
    echo FEHLER: Python wurde nicht gefunden.
    echo ============================================================
    echo.
    echo Bitte installieren: https://www.python.org/downloads/
    echo Beim Installer "Add Python to PATH" anhaken.
    echo.
    pause
    exit /b 1
)

REM --- Fehlerlog leeren ---
if exist "arsxai_error.log" del "arsxai_error.log"

REM --- Pflichtabhaengigkeiten pruefen ---
python -c "import numpy, matplotlib, tkinter" >nul 2>&1
if %errorlevel% neq 0 (
    echo ============================================================
    echo FEHLER: Abhaengigkeiten fehlen.
    echo ============================================================
    echo.
    echo Bitte ausfuehren (in dieser Eingabeaufforderung):
    echo   pip install numpy matplotlib networkx hmmlearn sklearn-crfsuite seaborn
    echo.
    pause
    exit /b 1
)

REM --- Start mit pythonw (kein Konsolenfenster) ---
where pythonw >nul 2>&1
if %errorlevel% == 0 (
    start "" pythonw "%~dp0arsxai_app.py"
    echo Starte ARSXAI im Hintergrund ...
    echo.
    echo Warte auf Fenster (max. 5 Sekunden) ...
    timeout /t 5 /nobreak >nul
    if exist "arsxai_error.log" (
        echo.
        echo ============================================================
        echo FEHLER beim Start:
        echo ============================================================
        type "arsxai_error.log"
        echo.
        pause
    ) else (
        echo.
        echo Wenn das Fenster nicht erschienen ist:
        echo   1. Oeffnen Sie eine Eingabeaufforderung in diesem Ordner
        echo   2. Fuehren Sie aus: python arsxai_app.py
        echo   3. Teilen Sie uns die Ausgabe mit.
        echo.
        pause
    )
    exit /b 0
)

REM --- Fallback: python mit Konsole ---
python "%~dp0arsxai_app.py"
if %errorlevel% neq 0 (
    echo.
    echo Die Anwendung wurde mit Fehler beendet (Exit-Code %errorlevel%).
    pause
)