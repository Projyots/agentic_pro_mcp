# ══════════════════════════════════════════════════════════════════════════════
# Makefile — AgenticAI Pro developer workflows
# Usage: make <target>
# ══════════════════════════════════════════════════════════════════════════════

.PHONY: install install-dev sync lock lint format typecheck test test-cov \
        build run stop clean deploy

# ── uv binary (auto-detected) ─────────────────────────────────────────────────
UV := uv

# ── Setup ─────────────────────────────────────────────────────────────────────

## Install production dependencies only
install:
	$(UV) pip install --system -r requirements.txt

## Install all dependencies including dev tools
install-dev:
	$(UV) pip install --system -e ".[dev]"

## Sync environment exactly to uv.lock (recommended)
sync:
	$(UV) sync

## Regenerate uv.lock from pyproject.toml
lock:
	$(UV) lock
	@echo "uv.lock updated — commit this file."

# ── Code quality ──────────────────────────────────────────────────────────────

## Run ruff linter
lint:
	$(UV) run ruff check src/ tests/

## Run ruff formatter
format:
	$(UV) run ruff format src/ tests/

## Lint + format in one step (use before committing)
check: lint format

## Run mypy type checker
typecheck:
	$(UV) run mypy src/

# ── Testing ───────────────────────────────────────────────────────────────────

## Run tests
test:
	$(UV) run pytest tests/

## Run tests with coverage report
test-cov:
	$(UV) run pytest tests/ \
		--cov=src \
		--cov-report=term-missing \
		--cov-report=xml:coverage.xml

## Run a single test file  e.g: make test-file FILE=tests/test_rag.py
test-file:
	$(UV) run pytest $(FILE) -v

# ── Docker ────────────────────────────────────────────────────────────────────

## Build Docker image locally
build:
	docker build -t agenticai-pro:local .

## Start the API locally via docker-compose
run:
	docker compose up --build

## Stop docker-compose
stop:
	docker compose down

## Start without rebuilding
up:
	docker compose up

# ── Infrastructure & deploy ───────────────────────────────────────────────────

## Provision Azure infrastructure (run once)
provision:
	bash infrastructure/provision.sh

## Build image, push to ACR, deploy to ACA
deploy:
	bash infrastructure/deploy.sh

# ── Housekeeping ──────────────────────────────────────────────────────────────

## Remove all __pycache__, .pyc, coverage artefacts
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml

## Show all available targets
help:
	@echo ""
	@echo "AgenticAI Pro — available make targets:"
	@echo ""
	@grep -E '^##' Makefile | sed 's/## /  /'
	@echo ""
