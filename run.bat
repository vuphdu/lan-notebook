@echo off
echo Starting Open Notebook LAN...
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created.
    echo.
)

REM Activate virtual environment
call venv\Scripts\activate

REM Install/upgrade dependencies
echo Checking dependencies...
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo.

REM Start backend in background
echo Starting Backend API...
start "Open Notebook Backend" cmd /k "venv\Scripts\activate && python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload"

REM Wait a moment for backend to start
timeout /t 3 /nobreak > nul

REM Start frontend
echo Starting Frontend UI...
echo.
echo ========================================
echo Open Notebook LAN is starting...
echo Backend API: http://localhost:8000
echo Frontend UI: http://localhost:8501
echo ========================================
echo.

streamlit run app.py --server.port 8501
