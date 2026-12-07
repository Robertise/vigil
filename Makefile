# Vigil — run `make` (or `make help`) to list targets.
# POSIX sh only: works on Linux, macOS, WSL and Git Bash.

SHELL := /bin/sh
.DEFAULT_GOAL := help

# uv on PATH if present, else where the official installer puts it.
UV ?= $(shell command -v uv 2>/dev/null || echo "$(HOME)/.local/bin/uv")

.PHONY: help setup lock check-data train stream score-batch demo-failures test lint clean

help: ## List available targets
	@echo "Usage: make <target>"
	@echo ""
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install uv if missing, then create .venv from uv.lock (uv fetches Python 3.11 if needed)
	@if ! command -v "$(UV)" >/dev/null 2>&1; then \
		echo ">> uv not found. Installing it with the official installer: https://astral.sh/uv/install.sh"; \
		curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh; \
		echo ">> uv installed to $(HOME)/.local/bin (this Makefile finds it there even if it is not on PATH yet)."; \
	fi
	@command -v "$(UV)" >/dev/null 2>&1 || { \
		echo "ERROR: uv not found at '$(UV)'. Install it by hand: https://docs.astral.sh/uv/getting-started/installation/"; \
		exit 1; }
	"$(UV)" sync --frozen
	@"$(UV)" run python --version

lock: ## Re-resolve uv.lock and re-export the pinned requirements.txt
	"$(UV)" lock
	"$(UV)" export --frozen --no-dev --no-hashes --no-emit-project --format requirements-txt -o requirements.txt

check-data: ## Verify data/raw/*.csv against data/raw/SHA256SUMS
	@cd data/raw && if command -v sha256sum >/dev/null 2>&1; then \
		sha256sum -c SHA256SUMS; \
	else \
		shasum -a 256 -c SHA256SUMS; \
	fi

train: ## Retrain + evaluate; writes models/ and reports/ (NOT needed to run the pipeline: the model is committed)
	"$(UV)" run python -m vigil.train

stream: ## Replay the stream file through producer -> local log -> worker; writes outputs/
	"$(UV)" run python -m vigil.run_stream

score-batch: ## Score the whole stream file in one batch (parity reference); writes outputs/batch_scores.csv
	"$(UV)" run python -m vigil.score_batch

demo-failures: ## Run the four failure scenarios in temp dirs and print PASS/FAIL
	"$(UV)" run python -m vigil.demo_failures

test: ## Run the test suite
	"$(UV)" run pytest -q

lint: ## Lint with ruff
	"$(UV)" run ruff check src tests

clean: ## Remove caches (never touches data/, models/ or .venv/)
	rm -rf .pytest_cache .ruff_cache .coverage
	find . -path ./.venv -prune -o -type d \( -name __pycache__ -o -name '*.egg-info' \) -prune -exec rm -rf {} +
