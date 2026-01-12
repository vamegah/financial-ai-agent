# Production Deployment Guide

## Security Checklist

### Environment Variables
1. Copy `.env.example` to `.env` and update all values
2. Generate secure passwords for database credentials
3. Set `ENVIRONMENT=production`
4. Configure specific `ALLOWED_ORIGINS` (remove wildcards)

### Database Security
```bash
# Generate secure password
POSTGRES_PASSWORD=$(openssl rand -base64 32)
```

### SSL/TLS Configuration
- Use HTTPS in production
- Configure SSL certificates
- Set secure headers

### Resource Limits
- Monitor CPU/memory usage
- Adjust Docker resource limits based on load
- Set up auto-scaling if needed

## Deployment Steps

1. **Environment Setup**
   ```bash
   cp .env.example .env
   # Edit .env with production values
   ```

2. **Build and Deploy**
   ```bash
   docker-compose up -d --build
   ```

3. **Health Checks**
   ```bash
   curl http://localhost:8000/health
   curl http://localhost:8001/health
   curl http://localhost:8002/health
   curl http://localhost:8003/health
   ```

4. **Monitoring Setup**
   - Configure log aggregation
   - Set up metrics collection
   - Configure alerting

## Security Best Practices

- Use non-root users in containers ✓
- Secure database credentials ✓
- Restrict CORS origins ✓
- Enable resource limits ✓
- Regular security updates
- Network segmentation
- Backup strategy