# Start All Financial AI Agent Services with Docker

Write-Host "`n╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║   Financial AI Agents - Docker Deployment Startup      ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

# Navigate to workspace directory
Set-Location C:\Financial-AI-Agent-Project\financial-ai-agents-workspace

Write-Host "[1/5] Checking Docker availability..." -ForegroundColor Yellow
if (!(Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "✗ Docker is not installed or not in PATH" -ForegroundColor Red
    Write-Host "`nPlease install Docker Desktop from: https://www.docker.com/products/docker-desktop" -ForegroundColor Yellow
    exit 1
}
Write-Host "✓ Docker is available" -ForegroundColor Green

Write-Host "`n[2/5] Stopping any existing containers..." -ForegroundColor Yellow
docker-compose down 2>&1 | Out-Null
Write-Host "✓ Cleanup complete" -ForegroundColor Green

Write-Host "`n[3/5] Building Docker images..." -ForegroundColor Yellow
Write-Host "(This may take several minutes on first run)`n" -ForegroundColor Gray
docker-compose build
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Build failed" -ForegroundColor Red
    exit 1
}
Write-Host "`n✓ Images built successfully" -ForegroundColor Green

Write-Host "`n[4/5] Starting all services..." -ForegroundColor Yellow
docker-compose up -d
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Failed to start services" -ForegroundColor Red
    exit 1
}
Write-Host "✓ Services started" -ForegroundColor Green

Write-Host "`n[5/5] Waiting for services to initialize (30 seconds)..." -ForegroundColor Yellow
Start-Sleep -Seconds 30

# Check service status
Write-Host "`n╔══════════════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "║            Service Status Check                         ║" -ForegroundColor Green
Write-Host "╚══════════════════════════════════════════════════════════╝`n" -ForegroundColor Green

$services = @(
    @{Name="TRACE Engine"; Port=8000; Container="trace-engine"},
    @{Name="SWIFTGuard"; Port=8001; Container="swiftguard"},
    @{Name="FinTool Analyst"; Port=8002; Container="fintool-analyst"},
    @{Name="Agentic Alpha"; Port=8003; Container="agentic-alpha"}
)

$running = 0
foreach ($svc in $services) {
    $status = docker ps --filter "name=$($svc.Container)" --format "{{.Status}}" 2>$null
    if ($status -like "*Up*") {
        Write-Host "  ✓ $($svc.Name.PadRight(20)) Port $($svc.Port) - RUNNING" -ForegroundColor Green
        Write-Host "    http://localhost:$($svc.Port)/docs" -ForegroundColor Gray
        $running++
    } else {
        Write-Host "  ✗ $($svc.Name.PadRight(20)) Port $($svc.Port) - STOPPED" -ForegroundColor Red
    }
}

Write-Host "`n╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║            Infrastructure Services                      ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

# Check PostgreSQL
$pgStatus = docker ps --filter "name=postgres" --format "{{.Status}}" 2>$null
if ($pgStatus -like "*Up*") {
    Write-Host "  ✓ PostgreSQL - Port 5432 - RUNNING" -ForegroundColor Green
} else {
    Write-Host "  ✗ PostgreSQL - Port 5432 - STOPPED" -ForegroundColor Red
}

# Check Redis
$redisStatus = docker ps --filter "name=redis" --format "{{.Status}}" 2>$null
if ($redisStatus -like "*Up*") {
    Write-Host "  ✓ Redis - Port 6379 - RUNNING" -ForegroundColor Green
} else {
    Write-Host "  ✗ Redis - Port 6379 - STOPPED" -ForegroundColor Red
}

# Summary
Write-Host "`n╔══════════════════════════════════════════════════════════╗" -ForegroundColor $(if($running -eq 4){'Green'}else{'Yellow'})
if ($running -eq 4) {
    Write-Host "║  SUCCESS! ALL 4 SERVICES ARE RUNNING!                  ║" -ForegroundColor Green
} else {
    Write-Host "║  WARNING: $running/4 services running                       ║" -ForegroundColor Yellow
}
Write-Host "╚══════════════════════════════════════════════════════════╝`n" -ForegroundColor $(if($running -eq 4){'Green'}else{'Yellow'})

if ($running -eq 4) {
    Write-Host "Next steps:" -ForegroundColor Cyan
    Write-Host "  • View logs: docker-compose logs -f" -ForegroundColor Gray
    Write-Host "  • Stop services: docker-compose down" -ForegroundColor Gray
    Write-Host "  • Restart service: docker-compose restart <service-name>" -ForegroundColor Gray
    Write-Host "`nDocumentation: DOCKER_DEPLOYMENT.md`n" -ForegroundColor Gray
} else {
    Write-Host "Troubleshooting:" -ForegroundColor Yellow
    Write-Host "  • Check logs: docker-compose logs" -ForegroundColor Gray
    Write-Host "  • View specific service: docker-compose logs <service-name>" -ForegroundColor Gray
    Write-Host "  • Restart: docker-compose restart" -ForegroundColor Gray
}
