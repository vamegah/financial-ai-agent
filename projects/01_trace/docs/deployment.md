# TRACE Engine Deployment Guide

## Overview

This guide covers the deployment of TRACE Engine in various environments, from local development to production.

## Prerequisites

### System Requirements

#### Development Environment
- **CPU**: 4+ cores
- **RAM**: 8+ GB
- **Storage**: 20+ GB SSD
- **OS**: Linux/macOS/Windows (WSL2 recommended for Windows)

#### Production Environment
- **CPU**: 8+ cores
- **RAM**: 16+ GB
- **Storage**: 100+ GB SSD
- **OS**: Linux (Ubuntu 20.04+ or similar)

### Software Requirements
- **Python**: 3.10+
- **Docker**: 20.10+
- **Docker Compose**: 2.0+
- **PostgreSQL**: 13+
- **Redis**: 6+
- **Git**: 2.30+

## Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/yourorg/trace-engine.git
cd trace-engine
```

### 2. Environment Setup
```bash
# Copy environment template
cp .env.example .env

# Edit environment variables
nano .env  # or use your preferred editor
```

### 3. Docker Deployment
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Check services
docker-compose ps
```

### 4. Initialize Database
```bash
# Run migrations
docker-compose exec api alembic upgrade head

# Load sample data (optional)
docker-compose exec api python scripts/load_test_data.py --customers 50 --transactions 1000
```

### 5. Access Services
- API: http://localhost:8000
- API Documentation: http://localhost:8000/docs
- PGAdmin: http://localhost:5050 (admin@trace.com/trace123)
- Redis Commander: http://localhost:8081

## Detailed Deployment

### 1. Local Development

#### Manual Setup (Without Docker)
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install -r requirements-dev.txt

# Set environment variables
export DATABASE_URL="postgresql://trace_user:trace_password@localhost/trace_db"
export REDIS_URL="redis://localhost:6379/0"
export OPENAI_API_KEY="your-api-key"

# Run database migrations
alembic upgrade head

# Start services
# Terminal 1: PostgreSQL
docker run --name trace-postgres -e POSTGRES_PASSWORD=trace_password -p 5432:5432 -d postgres:15

# Terminal 2: Redis
docker run --name trace-redis -p 6379:6379 -d redis:7-alpine

# Terminal 3: TRACE API
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 4: Run tests
pytest tests/ -v
```

#### Using Makefile
```bash
# Install dependencies
make install

# Setup database
make db-setup

# Run tests
make test

# Start development server
make dev

# Run linting
make lint

# Run security checks
make security
```

### 2. Production Deployment

#### Docker Compose Production
```bash
# Use production configuration
docker-compose -f docker-compose.prod.yml up -d

# Scale services
docker-compose -f docker-compose.prod.yml up -d --scale api=4

# View production logs
docker-compose -f docker-compose.prod.yml logs -f --tail=100
```

#### Kubernetes Deployment

**Create Namespace**
```yaml
# kubernetes/namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
    name: trace-engine
```

**Apply Configuration**
```bash
# Create namespace
kubectl apply -f kubernetes/namespace.yaml

# Create secrets
kubectl create secret generic trace-secrets \
    --namespace trace-engine \
    --from-literal=database-url=postgresql://trace_user:trace_password@postgres/trace_db \
    --from-literal=redis-url=redis://redis:6379/0 \
    --from-literal=openai-api-key=your-api-key

# Deploy PostgreSQL
kubectl apply -f kubernetes/postgres.yaml

# Deploy Redis
kubectl apply -f kubernetes/redis.yaml

# Deploy TRACE API
kubectl apply -f kubernetes/trace-api.yaml

# Deploy ingress
kubectl apply -f kubernetes/ingress.yaml

# Check deployments
kubectl get all -n trace-engine
```

**Helm Chart (Alternative)**
```bash
# Add helm repository
helm repo add trace https://charts.trace.example.com

# Install TRACE Engine
helm install trace-engine trace/trace-engine \
    --namespace trace-engine \
    --set database.url=postgresql://trace_user:trace_password@postgres/trace_db \
    --set redis.url=redis://redis:6379/0 \
    --set openai.apiKey=your-api-key \
    --set replicaCount=3
```

#### Cloud Provider Deployment

**AWS ECS**
```bash
# Build and push Docker image
docker build -t your-account-id.dkr.ecr.region.amazonaws.com/trace-engine:latest .
docker push your-account-id.dkr.ecr.region.amazonaws.com/trace-engine:latest

# Deploy using CloudFormation
aws cloudformation deploy \
    --template-file cloudformation/trace-engine.yaml \
    --stack-name trace-engine \
    --capabilities CAPABILITY_IAM

# Or using CDK
cdk deploy TraceEngineStack
```

**Google Cloud Run**
```bash
# Build and push image
gcloud builds submit --tag gcr.io/your-project/trace-engine

# Deploy to Cloud Run
gcloud run deploy trace-engine \
    --image gcr.io/your-project/trace-engine \
    --platform managed \
    --region us-central1 \
    --allow-unauthenticated \
    --set-env-vars DATABASE_URL=postgresql://... \
    --set-env-vars REDIS_URL=redis://...
```

**Azure Container Instances**
```bash
# Create container group
az container create \
    --resource-group trace-resource-group \
    --name trace-engine \
    --image your-registry.azurecr.io/trace-engine:latest \
    --cpu 2 \
    --memory 4 \
    --ports 8000 \
    --environment-variables \
        DATABASE_URL=postgresql://... \
        REDIS_URL=redis://... \
        OPENAI_API_KEY=...
```

### 3. High Availability Setup

#### Multi-Region Deployment
```yaml
# kubernetes/multi-region.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
    name: trace-engine
    namespace: trace-engine
spec:
    replicas: 3
    strategy:
        type: RollingUpdate
        rollingUpdate:
            maxUnavailable: 1
            maxSurge: 1
    selector:
        matchLabels:
            app: trace-engine
    template:
        metadata:
            labels:
                app: trace-engine
        spec:
            affinity:
                podAntiAffinity:
                    preferredDuringSchedulingIgnoredDuringExecution:
                    - weight: 100
                        podAffinityTerm:
                            labelSelector:
                                matchExpressions:
                                - key: app
                                    operator: In
                                    values:
                                    - trace-engine
                            topologyKey: kubernetes.io/hostname
            containers:
            - name: trace-api
                image: your-registry/trace-engine:latest
                ports:
                - containerPort: 8000
                readinessProbe:
                    httpGet:
                        path: /health
                        port: 8000
                    initialDelaySeconds: 30
                    periodSeconds: 10
                livenessProbe:
                    httpGet:
                        path: /health
                        port: 8000
                    initialDelaySeconds: 30
                    periodSeconds: 30
```

#### Database High Availability
```yaml
# PostgreSQL with replication
apiVersion: apps/v1
kind: StatefulSet
metadata:
    name: postgres
    namespace: trace-engine
spec:
    serviceName: postgres
    replicas: 3
    selector:
        matchLabels:
            app: postgres
    template:
        metadata:
            labels:
                app: postgres
        spec:
            containers:
            - name: postgres
                image: postgres:15
                env:
                - name: POSTGRES_DB
                    value: "trace_db"
                - name: POSTGRES_USER
                    value: "trace_user"
                - name: POSTGRES_PASSWORD
                    valueFrom:
                        secretKeyRef:
                            name: postgres-secrets
                            key: password
                - name: REPLICATION_USER
                    value: "replicator"
                - name: REPLICATION_PASSWORD
                    valueFrom:
                        secretKeyRef:
                            name: postgres-secrets
                            key: replication-password
                ports:
                - containerPort: 5432
                    name: postgres
                volumeMounts:
                - name: postgres-data
                    mountPath: /var/lib/postgresql/data
    volumeClaimTemplates:
    - metadata:
            name: postgres-data
        spec:
            accessModes: [ "ReadWriteOnce" ]
            resources:
                requests:
                    storage: 20Gi
```

### 4. Security Hardening

#### Security Configuration
```yaml
# kubernetes/security.yaml
apiVersion: v1
kind: PodSecurityPolicy
metadata:
    name: trace-psp
spec:
    privileged: false
    allowPrivilegeEscalation: false
    requiredDropCapabilities:
        - ALL
    volumes:
        - 'configMap'
        - 'emptyDir'
        - 'projected'
        - 'secret'
        - 'downwardAPI'
        - 'persistentVolumeClaim'
    hostNetwork: false
    hostIPC: false
    hostPID: false
    runAsUser:
        rule: 'MustRunAsNonRoot'
    seLinux:
        rule: 'RunAsAny'
    supplementalGroups:
        rule: 'MustRunAs'
        ranges:
            - min: 1
                max: 65535
    fsGroup:
        rule: 'MustRunAs'
        ranges:
            - min: 1
                max: 65535
    readOnlyRootFilesystem: true
```

#### Network Policies
```yaml
# kubernetes/network-policies.yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
    name: trace-network-policy
    namespace: trace-engine
spec:
    podSelector:
        matchLabels:
            app: trace-engine
    policyTypes:
    - Ingress
    - Egress
    ingress:
    - from:
        - namespaceSelector:
                matchLabels:
                    name: ingress-nginx
        ports:
        - protocol: TCP
            port: 8000
    egress:
    - to:
        - podSelector:
                matchLabels:
                    app: postgres
        ports:
        - protocol: TCP
            port: 5432
    - to:
        - podSelector:
                matchLabels:
                    app: redis
        ports:
        - protocol: TCP
            port: 6379
    - to:
        - ipBlock:
                cidr: 0.0.0.0/0
                except:
                - 10.0.0.0/8
                - 172.16.0.0/12
                - 192.168.0.0/16
        ports:
        - protocol: TCP
            port: 443
```

### 5. Monitoring & Observability

#### Prometheus & Grafana Setup
```yaml
# kubernetes/monitoring.yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
    name: trace-engine
    namespace: trace-engine
spec:
    selector:
        matchLabels:
            app: trace-engine
    endpoints:
    - port: http
        interval: 30s
        path: /metrics
```

#### Custom Metrics
```python
# src/utils/metrics.py
from prometheus_client import Counter, Histogram, Gauge

# Define metrics
TRANSACTIONS_PROCESSED = Counter(
        'trace_transactions_processed_total',
        'Total number of transactions processed'
)

TRANSACTION_PROCESSING_TIME = Histogram(
        'trace_transaction_processing_seconds',
        'Time spent processing transactions',
        buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
)

ACTIVE_WORKFLOWS = Gauge(
        'trace_active_workflows',
        'Number of active workflows'
)
```

#### Logging Configuration
```yaml
# config/logging.yaml
version: 1
disable_existing_loggers: false

handlers:
    loki:
        class: logging.handlers.HTTPHandler
        host: loki.trace-engine.svc.cluster.local
        url: /loki/api/v1/push
        method: 'POST'
        
loggers:
    trace:
        level: INFO
        handlers: [loki]
        propagate: false
```

### 6. Backup & Disaster Recovery

#### Backup Strategy
```bash
#!/bin/bash
# scripts/backup.sh

# Backup PostgreSQL
pg_dump -h $POSTGRES_HOST -U $POSTGRES_USER $POSTGRES_DB > /backup/postgres-$(date +%Y%m%d-%H%M%S).sql

# Backup Redis
redis-cli -h $REDIS_HOST --rdb /backup/redis-$(date +%Y%m%d-%H%M%S).rdb

# Backup configuration
tar -czf /backup/config-$(date +%Y%m%d-%H%M%S).tar.gz /etc/trace/

# Upload to cloud storage
aws s3 sync /backup s3://trace-backups/$(date +%Y%m%d)
```

#### Recovery Procedures
```bash
#!/bin/bash
# scripts/recovery.sh

# Restore PostgreSQL
psql -h $POSTGRES_HOST -U $POSTGRES_USER $POSTGRES_DB < /backup/postgres-latest.sql

# Restore Redis
cat /backup/redis-latest.rdb | redis-cli -h $REDIS_HOST --pipe

# Restore configuration
tar -xzf /backup/config-latest.tar.gz -C /
```

### 7. Performance Tuning

#### Database Optimization
```sql
-- Create indexes for common queries
CREATE INDEX idx_transactions_timestamp ON transactions(timestamp);
CREATE INDEX idx_transactions_sender_id ON transactions(sender_id);
CREATE INDEX idx_transactions_recipient_id ON transactions(recipient_id);
CREATE INDEX idx_transactions_amount ON transactions(amount);
CREATE INDEX idx_transactions_risk_score ON transactions(risk_score);

-- Partition by date for large tables
CREATE TABLE transactions_y2024m01 PARTITION OF transactions
FOR VALUES FROM ('2024-01-01') TO ('2024-02-01');
```

#### Redis Optimization
```yaml
# redis.conf
maxmemory 2gb
maxmemory-policy allkeys-lru
save 900 1
save 300 10
save 60 10000
```

#### Application Tuning
```python
# config/settings.py
class PerformanceSettings(BaseSettings):
        # Connection pooling
        DB_POOL_SIZE: int = 20
        DB_MAX_OVERFLOW: int = 40
        DB_POOL_TIMEOUT: int = 30
        
        # Caching
        CACHE_TTL: int = 300  # 5 minutes
        CACHE_MAX_SIZE: int = 10000
        
        # Concurrency
        MAX_WORKERS: int = 10
        REQUEST_TIMEOUT: int = 30
        
        # Batch processing
        BATCH_SIZE: int = 100
        BATCH_TIMEOUT: int = 60
```

### 8. Scaling Strategies

#### Horizontal Scaling
```yaml
# kubernetes/hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
    name: trace-engine
    namespace: trace-engine
spec:
    scaleTargetRef:
        apiVersion: apps/v1
        kind: Deployment
        name: trace-engine
    minReplicas: 2
    maxReplicas: 10
    metrics:
    - type: Resource
        resource:
            name: cpu
            target:
                type: Utilization
                averageUtilization: 70
    - type: Resource
        resource:
            name: memory
            target:
                type: Utilization
                averageUtilization: 80
    - type: Pods
        pods:
            metric:
                name: trace_transactions_per_second
            target:
                type: AverageValue
                averageValue: 50
```

#### Database Scaling
```yaml
# Read replicas for analytics
apiVersion: v1
kind: Service
metadata:
    name: postgres-readonly
    namespace: trace-engine
spec:
    ports:
    - port: 5432
        targetPort: 5432
    selector:
        app: postgres
        role: replica
```

### 9. CI/CD Pipeline

#### GitHub Actions
```yaml
# .github/workflows/deploy.yml
name: Deploy TRACE Engine

on:
    push:
        branches: [ main ]
    pull_request:
        branches: [ main ]

jobs:
    test:
        runs-on: ubuntu-latest
        steps:
        - uses: actions/checkout@v3
        
        - name: Set up Python
            uses: actions/setup-python@v4
            with:
                python-version: '3.10'
        
        - name: Install dependencies
            run: |
                pip install -r requirements.txt
                pip install -r requirements-dev.txt
        
        - name: Run tests
            run: |
                pytest tests/ --cov=src --cov-report=xml
        
        - name: Upload coverage
            uses: codecov/codecov-action@v3
    
    build:
        needs: test
        runs-on: ubuntu-latest
        steps:
        - uses: actions/checkout@v3
        
        - name: Build Docker image
            run: docker build -t trace-engine:${{ github.sha }} .
        
        - name: Push to registry
            run: docker push trace-engine:${{ github.sha }}
    
    deploy:
        needs: build
        runs-on: ubuntu-latest
        steps:
        - name: Deploy to Kubernetes
            run: kubectl set image deployment/trace-engine trace-api=trace-engine:${{ github.sha }}
```

## Troubleshooting

### Common Issues

**Database Connection Failed**
```bash
# Check database status
docker-compose ps postgres

# View database logs
docker-compose logs postgres

# Test connection
psql -h localhost -U trace_user -d trace_db
```

**API Not Responding**
```bash
# Check API logs
docker-compose logs api

# Check health endpoint
curl http://localhost:8000/health

# Restart service
docker-compose restart api
```

**High Memory Usage**
```bash
# Monitor resource usage
docker stats

# Adjust memory limits in docker-compose.yml
services:
    api:
        deploy:
            resources:
                limits:
                    memory: 2G
```

## Support

For issues and questions:
- GitHub Issues: https://github.com/yourorg/trace-engine/issues
- Documentation: https://docs.trace-engine.com
- Community: https://community.trace-engine.com