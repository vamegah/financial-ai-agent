# Makefile
.PHONY: help install dev test lint format clean run docker-up docker-down

help:
	@echo "SWIFTGuard - Multi-Agent AI for SWIFT Security"
	@echo ""
	@echo "Available commands:"
	@echo "  install     Install production dependencies"
	@echo "  dev         Install development dependencies"
	@echo "  test        Run tests with coverage"
	@echo "  lint        Run code linters"
	@echo "  format      Format code with black and isort"
	@echo "  clean       Clean build artifacts"
	@echo "  run         Run the FastAPI server"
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

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

