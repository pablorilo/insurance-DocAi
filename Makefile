# Makefile for InsuranceDoc AI

.PHONY: help install dev test lint format clean docker-build docker-up docker-down run demo

# Default target
help:
	@echo "InsuranceDoc AI - Available commands:"
	@echo ""
	@echo "  install      Install production dependencies"
	@echo "  dev          Install development dependencies"
	@echo "  test         Run tests"
	@echo "  lint         Run linters"
	@echo "  format       Format code"
	@echo "  clean        Clean cache files"
	@echo ""
	@echo "  docker-build Build Docker images"
	@echo "  docker-up    Start services with Docker Compose"
	@echo "  docker-down  Stop services"
	@echo ""
	@echo "  run          Run API locally"
	@echo "  demo         Run demo script"

# ============================================
# Installation
# ============================================

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

# ============================================
# Development
# ============================================

run:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

demo:
	python scripts/demo.py

# ============================================
# Testing
# ============================================

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ --cov=src --cov-report=html --cov-report=term

# ============================================
# Code Quality
# ============================================

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

# ============================================
# Cleanup
# ============================================

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf htmlcov/ .coverage coverage.xml

# ============================================
# Docker
# ============================================

docker-build:
	docker-compose -f infrastructure/docker-compose.yml build

docker-up:
	docker-compose -f infrastructure/docker-compose.yml up -d

docker-down:
	docker-compose -f infrastructure/docker-compose.yml down

docker-logs:
	docker-compose -f infrastructure/docker-compose.yml logs -f
