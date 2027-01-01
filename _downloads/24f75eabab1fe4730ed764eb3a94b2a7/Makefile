# Active Inference Knowledge Environment
# Comprehensive build and development system

.PHONY: help setup clean test docs serve install-deps lint format check-all

# Default target
help:
	@echo "Active Inference Knowledge Environment"
	@echo "====================================="
	@echo ""
	@echo "Available targets:"
	@echo "  setup       - Set up development environment"
	@echo "  install-deps - Install all dependencies"
	@echo "  test        - Run all tests"
	@echo "  docs        - Generate documentation"
	@echo "  serve       - Start the knowledge platform"
	@echo "  lint         - Run the same lint checks as CI"
	@echo "  format       - Format code"
	@echo "  clean        - Clean build artifacts"
	@echo "  check-all    - Run lint and tests"
	@echo ""
	@echo "Learning paths:"
	@echo "  learn-foundations - Start foundations learning track"

# Environment setup with uv
setup:
	@echo "Setting up Active Inference Knowledge Environment..."
	@uv sync --dev
	@uv sync --extra test
	@make docs
	@echo "Setup complete! Run 'make serve' to start the platform."

install-deps:
	@echo "Installing dependencies..."
	@uv sync --dev
	@uv sync --extra test
	@echo "Dependencies installed."

# Testing with uv
test:
	@echo "Running all tests..."
	@uv run python -m pytest tests/ -v --tb=short --durations=10

test-all:
	@echo "Running comprehensive test suite..."
	@uv run python -m pytest tests/ -v --cov=src/ --cov-report=html --cov-report=term-missing --cov-fail-under=80

test-unit:
	@echo "Running unit tests..."
	@uv run python -m pytest tests/unit/ -v --tb=short

test-integration:
	@echo "Running integration tests..."
	@uv run python -m pytest tests/integration/ -v --tb=short

test-knowledge:
	@echo "Testing knowledge repository..."
	@uv run python -m pytest tests/knowledge/ -v --tb=short

test-fast:
	@echo "Running tests quickly..."
	@uv run python -m pytest tests/ -q --tb=no -x

test-parallel:
	@echo "Running tests in parallel..."
	@uv run python -m pytest tests/ -n auto -q --tb=short

test-coverage:
	@echo "Running tests with coverage..."
	@uv run python -m pytest tests/ --cov=src/ --cov-report=html:htmlcov --cov-report=term-missing --cov-fail-under=85

test-specific:
	@echo "Usage: make test-specific FILE=path/to/test_file.py"
	@uv run python -m pytest $(FILE) -v --tb=short

# Documentation
docs:
	uv run --locked --python 3.13 --extra docs sphinx-build -W -b html docs docs/_build

docs-serve: docs
	uv run --locked --python 3.13 --extra docs python -m http.server --bind 127.0.0.1 --directory docs/_build

# Platform services
serve:
	@echo "Starting Active Inference Knowledge Platform..."
	@uv run python platform/serve.py

# Code quality (mirrors the CI lint job)
lint:
	@echo "Running linting checks..."
	uv run black --check src/ tests/ scripts/check_ratchets.py
	uv run isort --check-only src/ tests/ scripts/check_ratchets.py
	uv run flake8 src/ tests/ scripts/check_ratchets.py
	uv run mypy src/
	uv run python scripts/check_ratchets.py mypy

format:
	@echo "Formatting code..."
	uv run black src/ tests/ scripts/check_ratchets.py
	uv run isort src/ tests/ scripts/check_ratchets.py

check-all: lint test
	@echo "All quality checks passed!"

# Learning paths
learn-foundations:
	@echo "Starting Foundations Learning Track..."
	@uv run active-inference knowledge learn foundations

# Deployment
deploy-local:
	@echo "Deploying locally..."
	@docker-compose up -d

deploy-production:
	@echo "Deploying to production..."
	@ansible-playbook deployment/production.yml

# Clean
clean:
	@echo "Cleaning build artifacts..."
	@rm -rf docs/_build/
	@rm -rf .coverage htmlcov/
	@rm -rf __pycache__ **/__pycache__/
	@rm -rf *.pyc **/*.pyc
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "Clean complete."

# Development utilities
shell:
	@echo "Starting development shell..."
	@uv run python
