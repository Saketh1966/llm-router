.PHONY: install dev-backend dev-frontend build-frontend test bench lint

install:
	python -m venv .venv
	.venv/bin/pip install -e ".[dev]"

dev-backend:
	uvicorn llm_router.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

build-frontend:
	cd frontend && npm run build

test:
	pytest -v

bench:
	python benchmarks/run_benchmarks.py

lint:
	ruff check llm_router tests benchmarks
