# SWIFTGuard: Multi-Agent AI for SWIFT Transaction Security

![SWIFTGuard Logo](https://img.shields.io/badge/SWIFTGuard-AI%20Powered%20Security-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-lightblue)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Overview

SWIFTGuard is an advanced multi-agent AI system designed to secure international financial messaging against sophisticated threats. It implements five agentic workflow patterns to validate SWIFT messages, detect fraud, screen for sanctions, ensure compliance, and automate transaction processing.

## Features

### 🛡️ Core Capabilities
- **SWIFT Message Validation**: Syntax, semantic, and business rule validation
- **Fraud Detection**: AI-powered detection of financial crime patterns
- **Sanctions Screening**: Real-time screening against global sanctions lists
- **Regulatory Compliance**: Automated compliance checking and reporting
- **Risk Assessment**: Comprehensive risk scoring and decision support

### 🤖 Agentic Workflow Patterns
1. **Prompt Chaining**: Sequential execution of dependent tasks
2. **Routing**: Intelligent routing to specialized processing paths
3. **Parallelization**: Concurrent execution of independent tasks
4. **Evaluator-Optimizer**: Iterative improvement through evaluation and refinement
5. **Orchestrator-Workers**: Central coordination of specialized worker agents

### 📊 Monitoring & Observability
- Real-time metrics and dashboards
- Alerting system with multiple notification channels
- Comprehensive logging and tracing
- Performance monitoring and optimization

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    API Layer (FastAPI)                      │
├─────────────────────────────────────────────────────────────┤
│            Workflow Patterns & Orchestration                │
├──────────────┬──────────────┬──────────────┬───────────────┤
│  Validation  │    Fraud     │  Sanctions   │  Compliance   │
│    Agent     │    Agent     │    Agent     │    Agent      │
├──────────────┴──────────────┴──────────────┴───────────────┤
│              Core Models & SWIFT Parser                     │
├─────────────────────────────────────────────────────────────┤
│                  External Integrations                      │
│         (Banking APIs, Sanctions DBs, Monitoring)           │
└─────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites
- Python 3.10+
- OpenAI API key
- Redis (for caching)
- PostgreSQL (for data persistence)

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourorg/swiftguard.git
cd swiftguard
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your configuration
```

5. **Run the application**
```bash
python main.py
```

## Usage

### API Endpoints

#### Process a SWIFT Message
```bash
curl -X POST "http://localhost:8000/api/v1/swift/process" \
    -H "Content-Type: application/json" \
    -d '{
        "raw_message": "{1:F01BANKBEBBAXXX1234567890}{2:I103BANKBEBBAXXXN}{4:\n:20:REF123456789\n:32A:240115USD100000,00\n:50A:/123456789012\nJOHN DOE\n:59:/987654321098\nJANE SMITH\n:70:INVOICE 1234\n:71A:SHA\n}",
        "process_workflow": "parallelization"
    }'
```

#### Validate SWIFT Message
```bash
curl -X POST "http://localhost:8000/api/v1/validation/validate" \
    -H "Content-Type: application/json" \
    -d '{
        "raw_message": "SWIFT_MESSAGE_HERE",
        "strict_mode": true
    }'
```

#### Get System Dashboard
```bash
curl "http://localhost:8000/api/v1/monitoring/dashboard"
```

### WebSocket Connections
Connect to WebSocket for real-time updates:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/client123');
ws.onmessage = (event) => {
        console.log('Received:', JSON.parse(event.data));
};
```

## Agentic Workflow Examples

### 1. Prompt Chaining Workflow
```python
from src.workflows.prompt_chaining import PromptChainingWorkflow

workflow = PromptChainingWorkflow()
result = await workflow.execute_chain(swift_message, "103")
```

### 2. Parallelization Workflow
```python
from src.workflows.parallelization import ParallelizationWorkflow

workflow = ParallelizationWorkflow(max_workers=5)
result = await workflow.execute_parallel_analysis(parsed_message)
```

### 3. Orchestrator-Workers Workflow
```python
from src.workflows.orchestrator_workers import OrchestratorWorkersWorkflow

workflow = OrchestratorWorkersWorkflow(max_workers=10)
result = await workflow.orchestrate_processing(batch_messages)
```

## Configuration

### Key Configuration Files
- `config/settings.py`: Main application settings
- `config/swift_config.yaml`: SWIFT-specific configuration
- `config/agent_config.yaml`: Agent configuration
- `config/monitoring_config.yaml`: Monitoring and alerting configuration

### Environment Variables
```bash
# OpenAI Configuration
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4

# Database
DATABASE_URL=postgresql://user:password@localhost/swiftguard

# External APIs
SANCTIONS_API_URL=https://api.sanctions.io
SANCTIONS_API_KEY=your_sanctions_api_key

# Monitoring
PROMETHEUS_ENABLED=true
SENTRY_DSN=your_sentry_dsn
```

## Testing

Run the test suite:

```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# Performance tests
pytest tests/performance/
```

## Deployment

### Docker Deployment
```bash
# Build the image
docker build -t swiftguard .

# Run with Docker Compose
docker-compose up -d
```

### Kubernetes Deployment
```yaml
# See k8s/ directory for Kubernetes manifests
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/ingress.yaml
```

## Monitoring & Alerting

SWIFTGuard includes comprehensive monitoring:

### Prometheus Metrics
- `swiftguard_messages_processed_total`
- `swiftguard_processing_time_seconds`
- `swiftguard_fraud_scores`
- `swiftguard_sanctions_matches_total`

### Grafana Dashboards
Pre-built dashboards are available in `monitoring/grafana/`

### Alert Channels
- Email notifications
- Slack integration
- SMS alerts (Twilio)
- Custom webhooks

## Security Considerations

### Data Protection
- All sensitive data encrypted at rest and in transit
- API authentication and authorization
- Audit logging for compliance

### Regulatory Compliance
- AML/CFT compliance checks
- OFAC sanctions screening
- GDPR data protection
- FATCA reporting

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support, please:
- Check the documentation
- Open an issue
- Contact the maintainers at support@swiftguard.com

## Acknowledgments

- Built with FastAPI
- Powered by OpenAI GPT
- Inspired by SWIFT financial messaging standards
- Developed for the financial services industry

---

**Disclaimer**: This is a demonstration system. For production use in financial institutions, additional security, compliance, and regulatory considerations must be addressed.