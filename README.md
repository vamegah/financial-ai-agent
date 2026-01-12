# Financial AI Agents Workspace

A production-ready multi-agent AI system for financial analysis, compliance, and trading operations.

## 🏗️ Architecture

### Services
- **TRACE Engine** (Port 8000) - Transaction Risk Analysis & Compliance
- **SWIFTGuard** (Port 8001) - SWIFT Message Security & Fraud Detection  
- **FinTool Analyst** (Port 8002) - Financial Analysis & Research
- **Agentic Alpha** (Port 8003) - AI Trading System

### Infrastructure
- **PostgreSQL** - Primary database
- **Redis** - Caching and session management
- **Docker Compose** - Container orchestration

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.11+ (for local development)

### Production Deployment

1. **Environment Setup**
   ```bash
   cp .env.example .env
   # Edit .env with your secure values
   ```

2. **Deploy Services**
   ```bash
   docker-compose up -d --build
   ```

3. **Verify Health**
   ```bash
   curl http://localhost:8000/health
   curl http://localhost:8001/api/health
   curl http://localhost:8002/health
   curl http://localhost:8003/health
   ```

### Local Development

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Individual Services**
   ```bash
   # TRACE Engine
   cd projects/01_trace && python main.py
   
   # SWIFTGuard
   cd projects/02_swiftguard && python main.py
   
   # FinTool Analyst
   cd projects/03_fintool_analyst && python main.py --interactive
   
   # Agentic Alpha
   cd projects/04_agentic_alpha && python main.py
   ```

## 📊 API Documentation

- **TRACE Engine**: http://localhost:8000/docs
- **SWIFTGuard**: http://localhost:8001/docs
- **FinTool Analyst**: Interactive CLI mode
- **Agentic Alpha**: http://localhost:8003/docs

## 🔒 Security Features

- ✅ Environment-based configuration
- ✅ Non-root container users
- ✅ Resource limits and restart policies
- ✅ CORS protection
- ✅ Database credential encryption
- ✅ Structured logging

## 🛠️ Development

### Code Formatting
```bash
python -m black .
```

### Testing
```bash
# Run tests for specific service
cd projects/01_trace && python -m pytest
```

### Monitoring
- Health checks: `/health` endpoints
- Logs: Structured JSON logging
- Metrics: Resource usage monitoring

## 📁 Project Structure

```
financial-ai-agents-workspace/
├── docker-compose.yml          # Container orchestration
├── .env.example               # Environment template
├── requirements.txt           # Python dependencies
├── logging.yaml              # Centralized logging config
├── PRODUCTION_GUIDE.md       # Deployment guide
└── projects/
    ├── 01_trace/             # Risk analysis engine
    ├── 02_swiftguard/        # SWIFT security system
    ├── 03_fintool_analyst/   # Financial analysis tools
    └── 04_agentic_alpha/     # AI trading system
```

## 🔧 Configuration

### Required Environment Variables
```bash
# Database
POSTGRES_DB=fintool
POSTGRES_USER=fintool
POSTGRES_PASSWORD=your_secure_password

# Security
ALLOWED_ORIGINS=https://yourdomain.com
ENVIRONMENT=production

# API Keys
OPENAI_API_KEY=your_openai_key
```

## 📈 Performance

- **Resource Limits**: CPU/Memory constraints per service
- **Auto-scaling**: Docker Compose resource management
- **Caching**: Redis for session and data caching
- **Database**: PostgreSQL with connection pooling

## 🚨 Production Checklist

- [ ] Update all passwords in `.env`
- [ ] Configure SSL/TLS certificates
- [ ] Set up monitoring and alerting
- [ ] Configure backup strategy
- [ ] Review security settings
- [ ] Test disaster recovery

## 📝 License

Proprietary - All rights reserved

## 🤝 Contributing

1. Follow Black code formatting
2. Add tests for new features
3. Update documentation
4. Ensure security best practices

## 📞 Support

For technical support and deployment assistance, contact the development team.