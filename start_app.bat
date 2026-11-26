@echo off
REM ---------------------------------------------------------------
REM  Starts the Ward Fund Allocator with the settings n8n expects.
REM  Double-click this file, or run it from the project folder.
REM ---------------------------------------------------------------
cd /d "%~dp0"

REM Must match the X-API-Key value inside the n8n workflow
set API_KEY=demo-key

REM Set OFFICER_PASSWORD in the environment before launching to choose your own password.
if not defined OFFICER_PASSWORD set OFFICER_PASSWORD=pick-a-password

REM Long random text used to sign login sessions. Change it for the cloud.
set SECRET_KEY=change-me-to-a-long-random-text

REM Keep the server on this computer only
set HOST=127.0.0.1

REM Keep the databases OUTSIDE OneDrive. OneDrive locks database files while it syncs them,
REM and that causes "database is locked" and upload errors.
set DATA_DIR=%LOCALAPPDATA%\WardFundAllocator
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"
set DB_FILE=%DATA_DIR%\allocator.db
set CHROMA_DIR=%DATA_DIR%\chroma_db

REM AI models (run: ollama list). Change the first name to a model you have.
set OLLAMA_MODEL=llama3.2
set EMBED_MODEL=nomic-embed-text

REM Prints what the AI model receives and answers in this window (remove when you are done testing)
set RAG_DEBUG=1

python app.py
pause
