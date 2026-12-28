SHELL := /bin/bash
PYTHON ?= python3
FRONTEND := frontend
BACKEND := backend

.PHONY: help backend-install frontend-install install dev-backend dev-frontend build serve test test-frontend clean

help:
	@echo "Targets:"
	@echo "  backend-install   pip install -r backend/requirements.txt"
	@echo "  frontend-install  npm install in frontend/"
	@echo "  dev-backend       uvicorn --reload on :8010"
	@echo "  dev-frontend      vite dev on :5173 (proxies /api to :8010)"
	@echo "  build             type-check + build frontend into frontend/dist"
	@echo "  serve             serve built UI + API on :8010"
	@echo "  test              run backend pytest suite"
	@echo "  test-frontend     run tsc --noEmit"
	@echo "  clean             remove build artifacts and run history"

backend-install:
	$(PYTHON) -m pip install -r $(BACKEND)/requirements.txt

frontend-install:
	cd $(FRONTEND) && npm install --no-audit --no-fund

install: backend-install frontend-install

dev-backend:
	cd $(BACKEND) && PYTHON=$(PYTHON) ./run.sh --reload

dev-frontend:
	cd $(FRONTEND) && npm run dev

build:
	cd $(FRONTEND) && npm run build

serve:
	cd $(BACKEND) && PYTHON=$(PYTHON) ./run.sh

test:
	cd $(BACKEND) && $(PYTHON) -m pytest tests -q

test-frontend:
	cd $(FRONTEND) && npm run lint

clean:
	rm -rf $(FRONTEND)/dist $(FRONTEND)/node_modules/.vite
	rm -f $(BACKEND)/data/runs/*.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
