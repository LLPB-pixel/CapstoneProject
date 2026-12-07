.PHONY: install dev lint test cov run eval docker-build docker-up clean

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

lint:
	ruff check src tests scripts

test:
	pytest tests/ -q

cov:
	pytest tests/ -q --cov=src --cov-report=term-missing

run:
	PYTHONPATH=src python -m uvicorn api.main:app --reload --port 8000

eval:
	python scripts/evaluate_pipeline.py --samples 1000

docker-build:
	docker build -t prompt-guard -f docker/Dockerfile .

docker-up:
	docker compose -f docker/docker-compose.yml up -d

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov
