.PHONY: install dev ui-deps lint format test eval run ui docker-build docker-run clean

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

lint:
	ruff check .

format:
	ruff format .
	ruff check . --fix

test:
	pytest

eval:
	python -m evals.run_evals

run:
	uvicorn app.main:app --reload --port 8000

ui-deps:
	pip install -r requirements-ui.txt

ui:
	streamlit run ui/streamlit_app.py

docker-build:
	docker build -t biolitmate:latest .

docker-run:
	docker run --rm -p 8000:8000 --env-file .env biolitmate:latest

clean:
	rm -rf data/index evals/reports .pytest_cache .ruff_cache __pycache__
