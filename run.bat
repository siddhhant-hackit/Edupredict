@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (set PY=py) else (set PY=python)
%PY% -c "import flask, flask_login, pandas, sklearn, xgboost, shap, waitress" >nul 2>nul
if not %errorlevel%==0 (
    echo Installing missing dependencies...
    %PY% -m pip install -r requirements.txt
)
%PY% app.py
pause
