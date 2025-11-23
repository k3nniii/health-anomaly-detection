@echo off
echo Starting Healthcare Anomaly Detection System...

start cmd /k "cd backend && venv\Scripts\activate && python app.py"
timeout /t 3 /nobreak

cd frontend
npm start