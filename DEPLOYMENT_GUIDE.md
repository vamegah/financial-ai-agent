# Financial AI Agents - Complete Deployment Guide

## Overview

This workspace contains 4 production-ready Financial AI Agent services:

1. **TRACE Engine** (Port 8000) - Transaction Risk Analysis & Compliance
2. **SWIFTGuard** (Port 8001) - SWIFT Message Security & Fraud Detection
3. **FinTool Analyst** (Port 8002) - Multi-Agent Financial Analysis with RAG
4. **Agentic Alpha** (Port 8003) - AI-Powered Trading System

## Quick Start (Recommended: Docker)

```powershell
cd C:\Financial-AI-Agent-Project\financial-ai-agents-workspace
.\start-docker.ps1
```

This will:
- Build all Docker images
- Start PostgreSQL and Redis
- Launch all 4 services
- Display status dashboard

**Access Services:**
- http://localhost:8000/docs - TRACE Engine API
- http://localhost:8001/docs - SWIFTGuard API  
- http://localhost:8002/docs - FinTool Analyst API
- http://localhost:8003/docs - Agentic Alpha API

## Alternative: Local Development Setup

If you don't have Docker installed:

```powershell
cd C:\Financial-AI-Agent-Project\financial-ai-agents-workspace
.\start-local.ps1
```

**Prerequisites:**
- Python 3.11+
- Virtual environments: `.venv-fintool` and `.venv-alpha`
- Local Redis (port 6379)
- Local PostgreSQL (port 5432)

## Service Details

### 1. TRACE Engine
**Purpose:** Real-time transaction monitoring and compliance checking

**Key Features:**
- AML/KYC compliance verification
- Sanctions screening
- Transaction risk scoring
- Regulatory reporting

**Dependencies:** PostgreSQL, Redis

### 2. SWIFTGuard
**Purpose:** SWIFT message validation and fraud detection

**Key Features:**
- Multi-agent workflow orchestration (5 patterns)
- Message parsing and validation
- Real-time fraud detection
- WebSocket monitoring

**Dependencies:** None (standalone)

### 3. FinTool Analyst
**Purpose:** Intelligent financial analysis and research

**Key Features:**
- Multi-agent system (Market, Portfolio, Risk, Research analysts)
- RAG-powered document analysis
- Memory management (short-term, long-term, vector)
- Real-time market data integration

**Dependencies:** PostgreSQL, Redis, ChromaDB

**Important:** This service requires UTF-8 environment. Use Docker for best results.

### 4. Agentic Alpha
**Purpose:** Automated trading system with AI decision-making

**Key Features:**
- Market analysis and signal generation
- Risk assessment
- Portfolio management
- Trade execution simulation

**Dependencies:** None (standalone)

## Docker Commands Reference

```powershell
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f
docker-compose logs -f fintool-analyst  # Specific service

# Restart services
docker-compose restart
docker-compose restart swiftguard  # Specific service

# Stop services
docker-compose down

# Rebuild after code changes
docker-compose build
docker-compose up -d --build

# Check status
docker-compose ps

# Access databases
docker-compose exec postgres psql -U fintool -d fintool
docker-compose exec redis redis-cli
```

## Troubleshooting

### Service won't start (Docker)
```powershell
# Check logs
docker-compose logs service-name

# Rebuild
docker-compose build --no-cache service-name
docker-compose up -d service-name
```

### FinTool Encoding Errors (Local)
**Problem:** Unicode characters cause errors on Windows

**Solutions:**
1. **Best:** Use Docker (UTF-8 by default)
2. **Alternative:** Set PowerShell encoding:
   ```powershell
   [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
   $env:PYTHONIOENCODING="utf-8"
   ```

### Port Already in Use
```powershell
# Find process
Get-NetTCPConnection -LocalPort 8000 | Select OwningProcess

# Kill process
Stop-Process -Id <PID>
```

### Database Connection Errors
```powershell
# Check if databases are running
docker-compose ps postgres redis

# Restart databases
docker-compose restart postgres redis
```

## Configuration

### Environment Variables

Create `.env` file in each project directory:

```env
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000

# Database
DATABASE_URL=postgresql://fintool:fintool_password@localhost:5432/fintool
REDIS_URL=redis://localhost:6379/0

# API Keys (add your keys)
OPENAI_API_KEY=your_key_here
ALPHA_VANTAGE_API_KEY=your_key_here
```

### Database Credentials

**PostgreSQL:**
- Host: localhost (or postgres in Docker)
- Port: 5432
- Database: fintool
- User: fintool
- Password: fintool_password

**Redis:**
- Host: localhost (or redis in Docker)
- Port: 6379
- Database: 0

## Development Workflow

### Making Code Changes

1. **Edit code** in your IDE
2. **Rebuild** the service:
   ```powershell
   docker-compose build service-name
   ```
3. **Restart** the service:
   ```powershell
   docker-compose up -d service-name
   ```

### Viewing Logs

```powershell
# All services
docker-compose logs -f

# Last 100 lines
docker-compose logs --tail=100 fintool-analyst

# Save to file
docker-compose logs > deployment.log
```

### Database Management

```powershell
# Backup
docker-compose exec postgres pg_dump -U fintool fintool > backup.sql

# Restore
docker-compose exec -T postgres psql -U fintool fintool < backup.sql

# Reset database
docker-compose down -v
docker-compose up -d
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Load Balancer                        │
└────────────┬────────────────────────────┬───────────────┘
             │                            │
    ┌────────▼────────┐          ┌────────▼────────┐
    │  TRACE Engine   │          │   SWIFTGuard    │
    │   (Port 8000)   │          │   (Port 8001)   │
    └────────┬────────┘          └─────────────────┘
             │
    ┌────────▼────────┐          ┌─────────────────┐
    │ FinTool Analyst │          │ Agentic Alpha   │
    │   (Port 8002)   │          │   (Port 8003)   │
    └────────┬────────┘          └─────────────────┘
             │
    ┌────────▼────────────────────────────┐
    │  Infrastructure Layer               │
    │  - PostgreSQL (Port 5432)          │
    │  - Redis (Port 6379)               │
    │  - ChromaDB (Embedded)             │
    └────────────────────────────────────┘
```

## Monitoring & Health Checks

### Health Endpoints

```powershell
# Check all services
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8001/api/health
Invoke-RestMethod http://localhost:8002/health
Invoke-RestMethod http://localhost:8003/health
```

### Metrics

Each service exposes metrics at `/metrics` endpoint (Prometheus format).

## Production Deployment

### Pre-deployment Checklist

- [ ] Update all API keys in environment variables
- [ ] Configure production database credentials
- [ ] Set up SSL/TLS certificates
- [ ] Enable authentication/authorization
- [ ] Configure CORS for production domains
- [ ] Set up monitoring and alerting
- [ ] Configure log aggregation
- [ ] Set resource limits in docker-compose.yml
- [ ] Enable backup automation
- [ ] Document deployment procedures

### Security Considerations

1. **Never commit** `.env` files or API keys
2. **Use secrets management** (Azure Key Vault, AWS Secrets Manager)
3. **Enable HTTPS** in production
4. **Restrict CORS** origins
5. **Use strong database passwords**
6. **Enable rate limiting**
7. **Set up firewalls**
8. **Regular security updates**

## Support & Documentation

- **API Documentation:** http://localhost:<port>/docs
- **Docker Deployment:** See `DOCKER_DEPLOYMENT.md`
- **Architecture:** See `.github/copilot-instructions.md`

## License

Proprietary - All Rights Reserved

## Contributors

Financial AI Agents Development Team
