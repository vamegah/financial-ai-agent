# Financial AI Agents - Docker Deployment

This solution runs all 4 Financial AI Agent services in Docker containers, resolving encoding issues and ensuring stability.

## Quick Start

```powershell
# Navigate to the workspace
cd C:\Financial-AI-Agent-Project\financial-ai-agents-workspace

# Start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f

# Stop all services
docker-compose down
```

## Services

| Service | Port | URL | Description |
|---------|------|-----|-------------|
| **TRACE Engine** | 8000 | http://localhost:8000/docs | Transaction Risk Analysis & Compliance |
| **SWIFTGuard** | 8001 | http://localhost:8001/docs | SWIFT Message Security |
| **FinTool Analyst** | 8002 | http://localhost:8002/docs | Multi-Agent Financial Analysis |
| **Agentic Alpha** | 8003 | http://localhost:8003/docs | AI Trading System |
| **PostgreSQL** | 5432 | - | Database (fintool/fintool_password) |
| **Redis** | 6379 | - | Cache & Memory Store |

## Commands

### Start Services
```powershell
docker-compose up -d              # Start all services in background
docker-compose up trace-engine    # Start specific service
```

### Monitor Services
```powershell
docker-compose ps                 # List running containers
docker-compose logs -f            # Follow all logs
docker-compose logs -f fintool-analyst  # Follow specific service logs
docker-compose top                # Show running processes
```

### Restart Services
```powershell
docker-compose restart            # Restart all services
docker-compose restart fintool-analyst  # Restart specific service
```

### Stop Services
```powershell
docker-compose stop               # Stop all services (keep containers)
docker-compose down               # Stop and remove containers
docker-compose down -v            # Stop, remove containers, and delete volumes
```

### Rebuild After Code Changes
```powershell
docker-compose build              # Rebuild all images
docker-compose build fintool-analyst  # Rebuild specific service
docker-compose up -d --build      # Rebuild and restart
```

## Health Checks

```powershell
# Check all services
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8001/api/health
Invoke-RestMethod http://localhost:8002/health
Invoke-RestMethod http://localhost:8003/health

# Check databases
docker-compose exec postgres pg_isready -U fintool
docker-compose exec redis redis-cli ping
```

## Accessing Logs

```powershell
# All services
docker-compose logs -f

# Specific service with last 100 lines
docker-compose logs --tail=100 fintool-analyst

# Save logs to file
docker-compose logs > logs.txt
```

## Database Access

```powershell
# Connect to PostgreSQL
docker-compose exec postgres psql -U fintool -d fintool

# Connect to Redis
docker-compose exec redis redis-cli
```

## Troubleshooting

### Service won't start
```powershell
# Check logs
docker-compose logs service-name

# Rebuild the image
docker-compose build --no-cache service-name
docker-compose up -d service-name
```

### Port already in use
```powershell
# Find process using port
Get-NetTCPConnection -LocalPort 8000 | Select OwningProcess
Stop-Process -Id <PID>
```

### Reset everything
```powershell
# Stop everything and clean up
docker-compose down -v
docker-compose up -d --build
```

## Environment Variables

Edit `docker-compose.yml` to customize:

- `DATABASE_URL` - PostgreSQL connection string
- `REDIS_URL` - Redis connection string
- `API_HOST` - Service bind address (default: 0.0.0.0)
- `API_PORT` - Service port
- `OPENAI_API_KEY` - OpenAI API key (add to relevant services)

## Benefits of Docker Deployment

1. **UTF-8 Encoding** - Containers use UTF-8 by default, fixing FinTool encoding issues
2. **Isolation** - Each service runs independently
3. **Consistency** - Same environment on all machines
4. **Easy Restart** - Services automatically restart on failure
5. **Clean State** - Easy to reset and start fresh
6. **Log Management** - Centralized logging
7. **Resource Control** - Container resource limits

## Next Steps

1. Add API keys to environment variables
2. Configure production database credentials
3. Set up volume mounts for persistent data
4. Add monitoring with Prometheus/Grafana
5. Implement CI/CD pipeline
