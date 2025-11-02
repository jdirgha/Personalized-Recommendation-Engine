.PHONY: help venv install data-synth data-amazon preprocess embed train-als train-hybrid eval api demo test clean clean-all

help:
	@echo "RecSys-BERT-ALS Makefile"
	@echo ""
	@echo "Available targets:"
	@echo "  venv          - Create virtual environment"
	@echo "  install       - Install dependencies"
	@echo "  data-synth    - Generate synthetic dataset"
	@echo "  data-amazon   - Download Amazon reviews dataset"
	@echo "  preprocess    - Preprocess data (filter, split)"
	@echo "  embed         - Generate BERT embeddings"
	@echo "  train-als     - Train ALS model"
	@echo "  train-hybrid  - Build hybrid recommendations"
	@echo "  eval          - Evaluate all models"
	@echo "  api           - Start FastAPI server"
	@echo "  demo          - Start Streamlit demo"
	@echo "  test          - Run pytest tests"
	@echo "  clean         - Remove processed data and models"
	@echo "  clean-all     - Remove everything including raw data"
	@echo ""
	@echo "Quick start: make venv && source venv/bin/activate && make install && make data-synth && make preprocess && make embed && make train-als && make train-hybrid && make eval"

venv:
	@echo "Creating virtual environment..."
	python3 -m venv venv
	@echo ""
	@echo "Virtual environment created."
	@echo "Activate it with:"
	@echo "  source venv/bin/activate  (Linux/Mac)"
	@echo "  venv\\Scripts\\activate     (Windows)"

install:
	@echo "Installing dependencies..."
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo "Dependencies installed."

data-synth:
	@echo "Generating synthetic data..."
	python scripts/generate_synthetic.py
	@echo "Synthetic data generated."

data-amazon:
	@echo "Downloading Amazon reviews dataset..."
	python scripts/download_amazon_reviews.py
	@echo "Amazon data downloaded."

preprocess:
	@echo "Preprocessing data..."
	python scripts/preprocess.py
	@echo "Data preprocessed."

embed:
	@echo "Generating BERT embeddings (this may take several minutes)..."
	python scripts/embed_bert.py
	@echo "Embeddings generated."

train-als:
	@echo "Training ALS model..."
	python scripts/train_als.py
	@echo "ALS model trained."

train-hybrid:
	@echo "Building hybrid recommendations..."
	python scripts/train_hybrid.py
	@echo "Hybrid recommendations built."

eval:
	@echo "Evaluating models..."
	python scripts/evaluate.py
	@echo "Evaluation complete. Check data/processed/metrics_report.md"

recommend:
	@echo "Example: make recommend USER=user_123 K=20 STRATEGY=hybrid"
	python scripts/recommend.py --user_id $(USER) --k $(K) --strategy $(STRATEGY)

api:
	@echo "Starting FastAPI server..."
	bash scripts/serve_api.sh

demo:
	@echo "Starting Streamlit demo..."
	bash scripts/serve_streamlit.sh

test:
	@echo "Running tests..."
	pytest tests/ -v --tb=short
	@echo "Tests complete."

clean:
	@echo "Cleaning processed data and models..."
	rm -rf data/processed/*.parquet
	rm -rf data/processed/*.npz
	rm -rf data/processed/*.csv
	rm -rf data/processed/*.md
	rm -rf data/models/*
	@echo "Cleaned."

clean-all: clean
	@echo "Cleaning raw data..."
	rm -rf data/raw/*.csv
	rm -rf data/raw/*.json
	@echo "All data cleaned."

# Docker targets
docker-build-api:
	docker build -f docker/Dockerfile.api -t recsys-api .

docker-run-api:
	docker run -p 8000:8000 recsys-api

docker-build-dev:
	docker build -f docker/Dockerfile.dev -t recsys-dev .

docker-run-dev:
	docker run -it -v $(PWD):/workspace recsys-dev bash

