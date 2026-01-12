# FinTool Analyst

An advanced AI financial analyst assistant system with multi-agent architecture, comprehensive tool integration, and intelligent memory management.

## 🚀 Features

- **Multi-Agent Architecture**: Specialized agents for market analysis, portfolio management, risk assessment, and research
- **Comprehensive Tool Library**: 50+ financial tools for data retrieval, calculations, and analysis
- **Intelligent Memory Systems**: Short-term, long-term, and vector-based memory with semantic search
- **Agentic RAG**: Advanced retrieval-augmented generation with reflection and refinement
- **Structured Outputs**: Type-safe financial models with Pydantic validation
- **State Management**: Robust state machine for complex workflows
- **API Interface**: REST API and WebSocket for real-time interaction
- **Evaluation Framework**: Comprehensive agent evaluation with test suites

## 📋 Prerequisites

- Python 3.9+
- OpenAI API key
- PostgreSQL (for long-term memory)
- Redis (for short-term memory)
- Optional: Alpha Vantage, Serper API keys

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/fintool-analyst.git
cd fintool-analyst
```

### 2. Set up environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# OPENAI_API_KEY=your_key_here
# ALPHA_VANTAGE_API_KEY=your_key_here
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up databases

```bash
# Using Docker (recommended)
docker-compose -f docker/docker-compose.yml up -d

# Or manually install PostgreSQL and Redis
```

## 🚦 Quick Start

### Run the API server

```bash
python -m src.api.main
```

- Access the API at: http://localhost:8000
- API Documentation: http://localhost:8000/docs

### Run interactive session

```bash
python main.py --interactive
```

### Evaluate the agent

```bash
python main.py --eval --suite basic
```

## 📁 Project Structure

```
fintool-analyst/
├── src/                          # Source code
│   ├── agents/                   # Agent implementations
│   ├── core/                     # Core framework
│   ├── memory/                   # Memory systems
│   ├── models/                   # Data models
│   ├── rag/                      # RAG system
│   ├── tools/                    # Tool implementations
│   ├── api/                      # API implementation
│   └── evaluation/               # Evaluation framework
├── tests/                        # Test suites
├── config/                       # Configuration files
├── data/                         # Data storage
├── docker/                       # Docker configuration
└── docs/                         # Documentation
```

## 🔧 Configuration

Edit `config/settings.py` or use environment variables:

```bash
# Required
OPENAI_API_KEY=sk-...

# Optional but recommended
ALPHA_VANTAGE_API_KEY=your_key
SERPER_API_KEY=your_key
DATABASE_URL=postgresql://user:pass@localhost/fintool
REDIS_URL=redis://localhost:6379
```

## 📊 Usage Examples

### 1. Basic Analysis

```python
from src.agents.fintool_analyst import FinToolAnalyst

analyst = FinToolAnalyst()
await analyst.initialize()

response = await analyst.analyze_query(
    "What is the current market sentiment for tech stocks?"
)
print(response)
```

### 2. Portfolio Analysis

```python
portfolio_data = {
    "portfolio_id": "my_portfolio",
    "positions": [
        {"symbol": "AAPL", "quantity": 100, "average_cost": 150},
        {"symbol": "MSFT", "quantity": 50, "average_cost": 300}
    ]
}

analysis = await analyst.analyze_portfolio(portfolio_data)
```

### 3. RAG Query

```python
from src.rag.agentic_rag import AgenticRAG

rag = AgenticRAG(vector_memory, analyst)
results = await rag.query(
    "What are the key factors affecting oil prices in 2024?"
)
```

## 🧪 Evaluation

Run comprehensive evaluation:

```bash
# Run all test suites
python scripts/evaluate_agent.py --all

# Run specific test suite
python scripts/evaluate_agent.py --suite portfolio_analysis

# Generate evaluation report
python scripts/evaluate_agent.py --report
```

## 🐳 Docker Deployment

### Build and run

```bash
docker-compose -f docker/docker-compose.yml up --build
```

### Production deployment

```bash
# Build production image
docker build -t fintool-analyst:latest .

# Run with environment variables
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=your_key \
  -e DATABASE_URL=postgresql://... \
  fintool-analyst:latest
```

## 📈 Monitoring

- **API Health**: `GET /health`
- **System Status**: `GET /api/v1/status`
- **Tool Usage**: `GET /api/v1/tools/stats`
- **Memory Statistics**: `GET /api/v1/memory/stats`

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgements

- OpenAI for GPT models
- LangChain for inspiration
- Financial data providers
- Open source community

## 📚 Documentation

For detailed documentation, see:

- [Tool Guide](docs/tools.md)
- [API Documentation](docs/api.md)
- [Evaluation Guide](docs/evaluation.md)

## Summary

This comprehensive FinTool Analyst implementation provides:

1. **Complete Agent Framework** with state management and structured outputs
2. **Specialized Agents** for market, portfolio, risk, and research analysis
3. **Advanced Memory Systems** with short-term, long-term, and vector memory
4. **Extensive Tool Library** with 50+ financial tools
5. **Agentic RAG System** with reflection and refinement
6. **Full API Implementation** with REST and WebSocket support
7. **Comprehensive Evaluation Framework** with test suites
8. **Production-Ready Configuration** with Docker support
9. **Interactive Interface** for testing and development
10. **Complete Documentation** and examples

The system demonstrates all the principles from Course 3, creating a sophisticated, production-ready AI financial analyst that can handle complex financial queries, perform deep analysis, and provide actionable insights with full auditability and evaluation capabilities.