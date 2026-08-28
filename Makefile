# KAIROS — developer workflow (POSIX make; on Windows use Git Bash / WSL)

.DEFAULT_GOAL := help
COMPOSE := docker compose

.PHONY: help setup test lint unit demo serve seed train-meta \
        up down ps logs clean dashboard-install dashboard-dev dashboard-build \
        quality crap qa-worker

help: ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: ## install the package with dev + all extras
	pip install -e ".[all,dev]"

test: lint unit ## lint then run the full offline test-suite

lint: ## ruff over package and tests
	ruff check kairos/ tests/

unit: ## pytest in memory mode (no Docker needed)
	KAIROS_BACKEND=memory pytest -q

demo: ## end-to-end synthetic crisis scenario
	python scripts/demo.py

seed: ## push synthetic seed events through the pipeline
	python scripts/seed_data.py

serve: ## run the API locally (memory mode)
	uvicorn kairos.api.app:app --reload --port 8000

train-meta: ## train the meta-agent dispatch policy (bandit)
	kairos-train-meta --algo bandit --iters 500 --out checkpoints/meta_policy.json

up: ## start the full stack (Kafka/Neo4j/Qdrant/Redis/api/workers/monitoring)
	$(COMPOSE) up --build -d
	@echo "API     -> http://localhost:8000/docs"
	@echo "Grafana -> http://localhost:3000"

down: ## stop the stack (keep volumes)
	$(COMPOSE) down

ps: ## stack status
	$(COMPOSE) ps

logs: ## tail api logs
	$(COMPOSE) logs -f api agents ingestion

clean: ## stop the stack and delete volumes
	$(COMPOSE) down -v

dashboard-install: ## install dashboard deps
	cd dashboard && npm install

dashboard-dev: ## vite dev server with hot reload
	cd dashboard && npm run dev

dashboard-build: ## production dashboard bundle into dashboard/dist
	cd dashboard && npm run build

# -- code-quality gauntlet (see .claude/skills/code-quality-gauntlet/SKILL.md) --

# Modules that have been hardened with the gauntlet. The CRAP threshold is
# per-module; extend this list as new modules are added to the contract.
GAUNTLET_MODULES := kairos/agents/worker.py
CRAP_THRESHOLD ?= 6

crap: ## CRAP score on gauntlet-hardened modules (threshold=$(CRAP_THRESHOLD))
	@if [ ! -f coverage.json ]; then \
		echo "(generating coverage.json — first run)"; \
		KAIROS_BACKEND=memory coverage run --source=kairos -m pytest -q && \
		coverage json -o coverage.json; \
	fi
	@for mod in $(GAUNTLET_MODULES); do \
		echo ">>> CRAP: $$mod"; \
		python .claude/skills/code-quality-gauntlet/scripts/crap_score.py \
			$$mod --coverage coverage.json --threshold $(CRAP_THRESHOLD) || exit 1; \
	done

deps: ## enforce module layering from deps_rules.json
	python .claude/skills/code-quality-gauntlet/scripts/check_deps.py --rules deps_rules.json

qa-worker: ## run the agent-worker QA harness (CLI + end-to-end test)
	KAIROS_BACKEND=memory python scripts/qa_worker.py

quality: lint unit crap deps qa-worker ## full gauntlet: lint, unit, CRAP, deps, worker QA
	@echo ""
	@echo "quality: all gates green."
