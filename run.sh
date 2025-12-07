#!/bin/bash

echo "Starting Open Notebook LAN..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created."
    echo ""
fi

# Activate virtual environment
source venv/bin/activate

# Install/upgrade dependencies
echo "Checking dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo ""

# Start backend in background
echo "Starting Backend API..."
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload &
BACKEND_PID=$!

# Wait for backend to start
sleep 3

# Start frontend
echo "Starting Frontend UI..."
echo ""
echo "========================================"
echo "Open Notebook LAN is starting..."
echo "Backend API: http://localhost:8000"
echo "Frontend UI: http://localhost:8501"
echo "========================================"
echo ""

streamlit run app.py --server.port 8501

# Clean up when frontend is closed
kill $BACKEND_PID 2>/dev/null
