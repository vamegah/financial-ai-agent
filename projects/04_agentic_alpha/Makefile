# Makefile
.PHONY: help install dev test lint format clean run deploy

help:
	@echo "Agentic Alpha - Multi-Agent Trading System"
	@echo ""
	@echo "Available commands:"
	@echo "  install     Install production dependencies"
	@echo "  dev         Install development dependencies"
	@echo "  test        Run tests with coverage"
	@echo "  lint        Run code linters"
	@echo "  format      Format code with black and isort"
	@echo "  clean       Clean build artifacts"
	@echo "  run         Run the trading system"
	@echo "  deploy      Deploy to production"
	@echo "  docker-up   Start docker containers"
	@echo "  docker-down Stop docker containers"

install:
	pip install -e .

dev:
	pip install -e ".[dev]"
	pre-commit install

test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

lint:
	black --check src tests
	isort --check-only src tests
	mypy src

format:
	black src tests
	isort src tests

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

run:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

run-worker:
	celery -A src.core.trading_framework.celery_app worker --loglevel=info

run-beat:
	celery -A src.core.trading_framework.celery_app beat --loglevel=info

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

deploy:
	@echo "Deploying to production..."
	git push production main
	ssh production "cd /opt/agentic-alpha && make update"

update:
	git pull
	docker-compose -f docker/docker-compose.yml build
	docker-compose -f docker/docker-compose.yml up -d
	docker-compose -f docker/docker-compose.yml exec web alembic upgrade head

migrate:
	alembic revision --autogenerate -m "$(msg)"
	alembic upgrade head

rollback:
	alembic downgrade -1

seed-data:
	python scripts/seed_market_data.py
	python scripts/seed_compliance_rules.py

backtest:
	python scripts/backtest_strategy.py --strategy momentum --start 2023-01-01 --end 2023-12-31

stress-test:
	python scripts/stress_test.py --scenario market_crash --duration 3600

monitor:
	open http://localhost:3000  # Grafana
	open http://localhost:9090  # Prometheus