cd "E:\Git\notebook-llm\open-notebook\open-notebook-lan"
Write-Host "Starting Open Notebook Backend API..."
.\venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --log-level info
