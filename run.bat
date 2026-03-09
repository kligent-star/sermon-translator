#fastread 기반 속도개선판

@@echo off
cd /d %~dp0
start http://127.0.0.1:8016
python -m uvicorn app.main:app --reload --port 8016
pauseecho off
cd /d %~dp0
python -m uvicorn app.main:app --reload --port 8016
pause
