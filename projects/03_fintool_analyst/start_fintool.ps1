# Start FinTool Analyst with UTF-8 encoding
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING="utf-8"
$env:API_HOST="0.0.0.0"
$env:API_PORT="8002"

Write-Host "`n[*] Starting FinTool Analyst API on port 8002...`n"

& C:\Financial-AI-Agent-Project\.venv-fintool\Scripts\python.exe main.py
