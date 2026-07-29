# One command reproduces everything: `make run`.
SHELL := /bin/bash
COMPOSE := docker compose
PY := .venv/bin/python

.PHONY: help run down logs test test-fast lint metrics plots timing image-sizes venv clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

run: ## THE one command: db -> sweep -> load -> index -> refresh MV -> API on :8000
	$(COMPOSE) up --build --abort-on-container-failure --exit-code-from api api || true
	@echo
	@echo "API should be on http://localhost:8000/docs  (try /health first)"

up: ## same as run but detached
	$(COMPOSE) up --build -d

down: ## stop everything and drop the volume
	$(COMPOSE) down -v

logs: ## follow logs
	$(COMPOSE) logs -f

venv: ## local dev environment
	uv venv --python 3.12
	uv pip install -e ".[warehouse,api,plots]" --group dev

test: ## full suite including DB and API tests (needs OLP_DATABASE_URL)
	$(PY) -m pytest -q --cov=optical --cov=planner --cov-report=term-missing

test-fast: ## physics and planner only, no database needed
	$(PY) -m pytest -q -m "not db" --cov=optical --cov=planner --cov-report=term-missing

lint: ## ruff check + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

metrics: ## regenerate RESUME_METRICS.md from the live warehouse
	$(PY) scripts/measure_metrics.py

plots: ## regenerate the README figures
	$(PY) scripts/make_plots.py

timing: ## capture unindexed vs indexed query timing
	$(PY) scripts/measure_timing.py

image-sizes: ## record builder vs runtime image size
	docker build --target builder -t olp:builder . >/dev/null
	docker build --target runtime -t olp:runtime . >/dev/null
	@docker images --format '{{.Repository}}:{{.Tag}}\t{{.Size}}' | grep '^olp:'

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
