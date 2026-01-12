# Start All Financial AI Agents (Non-Docker Version)
# This script starts services using local Python environments

Write-Host "`n╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║   Financial AI Agents - Local Startup                  ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

$baseDir = "C:\Financial-AI-Agent-Project"
Set-Location $baseDir

# Check if virtual environments exist
$venvFintool = Test-Path "$baseDir\.venv-fintool\Scripts\python.exe"
$venvAlpha = Test-Path "$baseDir\.venv-alpha\Scripts\python.exe"

if (-not ($venvFintool -and $venvAlpha)) {
    Write-Host "✗ Virtual environments not found" -ForegroundColor Red
    Write-Host "Please create virtual environments first:`n" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv-fintool" -ForegroundColor Gray
    Write-Host "  python -m venv .venv-alpha`n" -ForegroundColor Gray
    exit 1
}

Write-Host "[*] Starting services in separate windows...`n" -ForegroundColor Yellow

# Start TRACE Engine (8000)
Write-Host "[1/4] Starting TRACE Engine (Port 8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit","-Command",
    "cd '$baseDir\financial-ai-agents-workspace\projects\01_trace'; `$env:API_HOST='0.0.0.0'; `$env:API_PORT='8000'; $baseDir\.venv-fintool\Scripts\python.exe main.py"
Start-Sleep 2

# Start SWIFTGuard (8001)
Write-Host "[2/4] Starting SWIFTGuard (Port 8001)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit","-Command",
    "cd '$baseDir\financial-ai-agents-workspace\projects\02_swiftguard'; `$env:API_HOST='0.0.0.0'; `$env:API_PORT='8001'; $baseDir\.venv-alpha\Scripts\python.exe main.py"
Start-Sleep 2

# Start FinTool Analyst (8002) with UTF-8 encoding
Write-Host "[3/4] Starting FinTool Analyst (Port 8002)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit","-Command",
    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; `$OutputEncoding = [System.Text.Encoding]::UTF8; cd '$baseDir\financial-ai-agents-workspace\projects\03_fintool_analyst'; `$env:PYTHONIOENCODING='utf-8'; `$env:API_HOST='0.0.0.0'; `$env:API_PORT='8002'; $baseDir\.venv-fintool\Scripts\python.exe main.py"
Start-Sleep 2

# Start Agentic Alpha (8003)
Write-Host "[4/4] Starting Agentic Alpha (Port 8003)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit","-Command",
    "cd '$baseDir\financial-ai-agents-workspace\projects\04_agentic_alpha'; `$env:API_PORT='8003'; $baseDir\.venv-alpha\Scripts\python.exe simplified_main.py"

Write-Host "`n[*] All services launching... Waiting 60 seconds for initialization..." -ForegroundColor Yellow
Start-Sleep -Seconds 60

# Check status
Write-Host "`n╔══════════════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "║            Service Status Check                         ║" -ForegroundColor Green
Write-Host "╚══════════════════════════════════════════════════════════╝`n" -ForegroundColor Green

$services = @{
    8000 = "TRACE Engine"
    8001 = "SWIFTGuard"
    8002 = "FinTool Analyst"
    8003 = "Agentic Alpha"
}

$running = 0
foreach ($port in $services.Keys | Sort-Object) {
    $name = $services[$port]
    $conn = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    if ($conn) {
        Write-Host "  ✓ $($name.PadRight(20)) Port $port - RUNNING" -ForegroundColor Green
        Write-Host "    http://localhost:$port/docs" -ForegroundColor Gray
        $running++
    } else {
        Write-Host "  ✗ $($name.PadRight(20)) Port $port - STOPPED" -ForegroundColor Red
    }
}

Write-Host ""
if ($running -eq 4) {
    Write-Host "╔════════════════════════════════════════════╗" -ForegroundColor Green
    Write-Host "║  SUCCESS! ALL 4 SERVICES ARE RUNNING!    ║" -ForegroundColor Green
    Write-Host "╚════════════════════════════════════════════╝" -ForegroundColor Green
} else {
    Write-Host "Status: $running/4 services running" -ForegroundColor Yellow
    Write-Host "`nCheck PowerShell windows for error messages" -ForegroundColor Gray
}

Write-Host "`nTo stop services: Close the PowerShell windows or use Ctrl+C`n" -ForegroundColor Gray
