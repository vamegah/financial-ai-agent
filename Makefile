# Root Makefile - helper commands
.PHONY: help docker-up docker-down run-trace run-swiftguard run-fintool run-alpha

help:
	@echo "Financial AI Agents Workspace"
	@echo "Commands:"
	@echo "  docker-up     Start root Postgres/Redis services"
	@echo "  docker-down   Stop root services"
	@echo "  run-trace     Run TRACE Engine"
	@echo "  run-swiftguard Run SWIFTGuard"
	@echo "  run-fintool   Run FinTool Analyst"
	@echo "  run-alpha     Run Agentic Alpha"

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

run-trace:
	python projects/01_trace/main.py

run-swiftguard:
	python projects/02_swiftguard/main.py

run-fintool:
	python projects/03_fintool_analyst/main.py

run-alpha:
	python projects/04_agentic_alpha/main.py

