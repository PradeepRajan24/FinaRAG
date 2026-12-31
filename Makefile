.PHONY: help install dev-install up down migrate test lint format clean quickstart verify

quickstart:
	./scripts/quickstart_phase1.sh

help:
	@echo "Financial RAG Analyzer - Development Commands"
	@echo ""
	@echo "Quick Start:"
	@echo "  make quickstart   - Complete Phase 1 setup (recommended)"
	@echo ""
	@echo "Setup:"
	@echo "  make install      - Install production dependencies"
	@echo "  make dev-install  - Install development dependencies"
	@echo ""
	@echo "Infrastructure:"
	@echo "  make up           - Start Docker services"
	@echo "  make down         - Stop Docker services"
	@echo "  make logs         - View Docker logs"
	@echo ""
	@echo "Database:"
	@echo "  make migrate      - Run database migrations"
	@echo "  make migration    - Create new migration"
	@echo ""
	@echo "Development:"
	@echo "  make run          - Run API server"
	@echo "  make test         - Run tests"
	@echo "  make lint         - Run linters"
	@echo "  make format       - Format code"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean        - Clean temporary files"

install:
	poetry install --no-dev

dev-install:
	poetry install

up:
	docker-compose up -d
	@echo "Waiting for services to be ready..."
	@sleep 5
	@echo "Services started!"
	@echo "PostgreSQL: localhost:5432"
	@echo "Redis: localhost:6379"
	@echo "MinIO: http://localhost:9001 (admin/minioadmin)"

down:
	docker-compose down

logs:
	docker-compose logs -f

migrate:
	poetry run alembic upgrade head

migration:
	@read -p "Enter migration message: " msg; \
	poetry run alembic revision --autogenerate -m "$$msg"

run:
	poetry run python -m financial_rag.api.main

worker:
	./scripts/start_worker.sh

test:
	poetry run pytest -v --cov=src/financial_rag --cov-report=html

test-quick:
	poetry run pytest -v -x

verify:
	poetry run python scripts/verify_phase1.py

lint:
	poetry run ruff check src/
	poetry run mypy src/

format:
	poetry run black src/ tests/
	poetry run ruff check --fix src/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/
