.PHONY: install train test run-api run-interactive clean docker-build format lint help

help:
	@echo "Available commands:"
	@echo "  make install          - Install dependencies"
	@echo "  make train            - Train the model"
	@echo "  make test             - Run tests"
	@echo "  make run-api          - Start API server"
	@echo "  make run-interactive  - Run interactive mode"
	@echo "  make clean            - Clean cache files"
	@echo "  make format           - Format code"
	@echo "  make lint             - Lint code"

install:
	pip install -r requirements.txt
	pip install -r requirements-dev.txt

train:
	python scripts/train_model.py

test:
	pytest tests/ -v --cov=src/recommender --cov-report=html

run-api:
	python scripts/run_api.py

run-interactive:
	python scripts/interactive_mode.py

docker-build:
	docker build -t place-recommender .

docker-run:
	docker-compose up

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.so" -delete
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .mypy_cache
	rm -rf logs/*.log

format:
	black src/ tests/ scripts/
	isort src/ tests/ scripts/

lint:
	flake8 src/ tests/ scripts/ --max-line-length=100
	mypy src/ --ignore-missing-imports