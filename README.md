# RecSys-BERT-ALS: Hybrid Recommendation System

A production-ready hybrid recommendation system combining **collaborative filtering** (ALS via PySpark) and **content-based embeddings** (BERT) to deliver personalized product recommendations.

## Overview

This system implements a hybrid recommendation approach:

- **Collaborative Filtering**: Apache Spark ALS (Alternating Least Squares) for learning user-item interaction patterns
- **Content-Based**: BERT embeddings (Hugging Face Transformers) for semantic understanding of item descriptions
- **Hybrid Ranking**: Configurable weighted blend of collaborative and content signals
- **Serving**: FastAPI REST API with in-memory caching
- **Demo**: Interactive Streamlit UI for experimentation

## Why ALS + BERT?

- **ALS** captures implicit user preferences and collaborative patterns at scale
- **BERT** provides rich semantic embeddings for cold-start items and content similarity
- **Hybrid** combines the strengths: personalization + semantic understanding
- Handles cold-start for both users (content fallback) and items (global popularity)

## Features

- Synthetic data generator for immediate testing  
- Optional Amazon Reviews dataset support  
- PySpark-based preprocessing and ALS training  
- BERT mean-pooled embeddings for items and user profiles  
- Hybrid ranker with configurable alpha blending  
- Offline evaluation (Recall@K, MAP@K, NDCG@K)  
- FastAPI with OpenAPI docs  
- Streamlit interactive demo  
- Docker support  
- pytest test suite  
- Deterministic and reproducible  

## Quick Start (Synthetic Data)

### 1. Setup Environment

```bash
cd recsys-bert-als
make venv        # Create virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate
make install     # Install dependencies
```

### 2. Generate Data & Train Models

```bash
make data-synth     # Generate ~5k users, ~2k items, ~200k interactions
make preprocess     # Clean and split data
make embed          # Generate BERT embeddings (takes ~5-10 min on CPU)
make train-als      # Train ALS model
make train-hybrid   # Build hybrid recommendations
make eval           # Evaluate all models
```

After `make eval`, check `data/processed/metrics_report.md` for performance comparison.

### 3. Serve API

```bash
make api   # FastAPI at http://127.0.0.1:8000
```

Visit http://127.0.0.1:8000/docs for interactive API documentation.

**Example API calls:**

```bash
# Health check
curl http://127.0.0.1:8000/health

# Get hybrid recommendations
curl "http://127.0.0.1:8000/users/user_123/recommendations?k=20&strategy=hybrid"

# ALS-only recommendations
curl "http://127.0.0.1:8000/users/user_456/recommendations?k=10&strategy=als"

# Content-only recommendations
curl "http://127.0.0.1:8000/users/user_789/recommendations?k=15&strategy=content"

# Get item metadata
curl "http://127.0.0.1:8000/items/item_42"
```

### 4. Launch Streamlit Demo

```bash
make demo   # Streamlit at http://127.0.0.1:8501
```

Features:
- Choose user, top-K, and recommendation strategy
- Adjust alpha slider for hybrid weighting
- View scores (ALS, content, hybrid) for each recommendation
- Simulate user feedback

## Using Real Data (Amazon Reviews)

```bash
# Download Amazon Electronics reviews
python scripts/download_amazon_reviews.py

# Then follow the same training pipeline
make preprocess
make embed
make train-als
make train-hybrid
make eval
```

## Project Structure

```
recsys-bert-als/
├── conf/
│   └── config.yaml           # Centralized configuration
├── data/
│   ├── raw/                  # Raw CSV files
│   ├── processed/            # Parquet files, ID maps
│   └── models/               # Saved models (ALS, embeddings)
├── docker/
│   ├── Dockerfile.api        # Production API image
│   └── Dockerfile.dev        # Development image
├── scripts/                  # CLI entry points
│   ├── generate_synthetic.py
│   ├── download_amazon_reviews.py
│   ├── preprocess.py
│   ├── train_als.py
│   ├── embed_bert.py
│   ├── train_hybrid.py
│   ├── evaluate.py
│   ├── recommend.py
│   ├── serve_api.sh
│   ├── serve_streamlit.sh
│   └── run_all.sh
├── src/                      # Core library
│   ├── config.py
│   ├── logging_utils.py
│   ├── io_utils.py
│   ├── data/                 # Data processing
│   │   ├── schema.py
│   │   ├── preprocess.py
│   │   └── splits.py
│   ├── models/               # ML models
│   │   ├── als_trainer.py
│   │   ├── bert_embedder.py
│   │   └── hybrid_ranker.py
│   ├── evaluation/           # Metrics
│   │   ├── metrics.py
│   │   └── offline_eval.py
│   ├── api/                  # FastAPI
│   │   ├── app.py
│   │   ├── dto.py
│   │   ├── service.py
│   │   └── storage.py
│   └── demo/
│       └── app_streamlit.py
├── tests/                    # pytest suite
├── Makefile
├── requirements.txt
└── README.md
```

## Configuration

Edit `conf/config.yaml` to customize:

- **Paths**: data directories, model output paths
- **Spark**: memory, cores
- **ALS**: rank, regularization, implicit alpha
- **BERT**: model name (default: bert-base-uncased), batch size, max length
- **Hybrid**: alpha (0=content-only, 1=ALS-only), candidate pool size, top-K
- **Evaluation**: K values for metrics

Example:

```yaml
hybrid:
  alpha: 0.6              # 60% ALS, 40% content
  candidate_top_m: 500    # Consider top-500 from each model
  top_k: 20               # Return top-20 recommendations
```

## Commands Reference

| Command | Description |
|---------|-------------|
| `make venv` | Create virtual environment |
| `make install` | Install Python dependencies |
| `make data-synth` | Generate synthetic dataset |
| `make preprocess` | Clean and split data |
| `make embed` | Generate BERT embeddings |
| `make train-als` | Train ALS model |
| `make train-hybrid` | Build hybrid recommendations |
| `make eval` | Evaluate all models |
| `make api` | Start FastAPI server |
| `make demo` | Start Streamlit demo |
| `make test` | Run pytest suite |
| `make clean` | Remove data/models (keeps raw) |

## API Endpoints

**GET /health**
- Health check

**GET /users/{user_id}/recommendations**
- Query params: `k` (default 20), `strategy` (hybrid/als/content)
- Returns: List of recommended items with scores

**GET /items/{item_id}**
- Returns: Item metadata (title, description, category)

**POST /users/{user_id}/feedback**
- Body: `{"item_id": "...", "action": "click|purchase"}`
- Logs feedback for potential online updates

## Evaluation Metrics

Offline metrics computed on validation and test sets:

- **Recall@K**: Fraction of relevant items retrieved in top-K
- **MAP@K**: Mean Average Precision
- **NDCG@K**: Normalized Discounted Cumulative Gain

The system evaluates three strategies:
1. ALS-only
2. Content-only (BERT cosine similarity)
3. Hybrid (configurable blend)

Results saved to `data/processed/metrics_report.md`.

## Design Decisions

### Data Preprocessing
Filters users/items with too few interactions (configurable thresholds). Uses chronological per-user splits where the last N interactions go to validation/test. Implements contiguous ID mapping for Spark ALS compatibility.

### ALS (Collaborative Filtering)
Runs in implicit feedback mode by default, converting ratings to confidence scores. Uses nonnegative constraints for interpretability. User and item factors are extracted for scoring new recommendations.

### BERT Embeddings
Uses mean pooling over valid tokens (excluding padding). Item embeddings combine title + [SEP] + description. User profiles are computed as weighted mean of their interacted item embeddings, with optional recency decay.

### Hybrid Ranker
Generates candidates from top-M results from both ALS and content-based approaches. Normalizes scores to [0,1] using either min-max or z-score normalization. Final hybrid score blends the two: `s_hybrid = α * s_als + (1-α) * s_content`. Already-seen items can be excluded (configurable).

### Cold Start Handling
New users fall back to content-based recommendations or popularity. New items use BERT embeddings since they don't have ALS factors yet. Missing data triggers warnings and uses popularity-based defaults.

## Performance Notes

**Resource Usage (Synthetic Dataset):**
- Preprocessing: ~1-2 min
- BERT embeddings: ~5-10 min on CPU (2k items)
- ALS training: ~1-2 min
- Total pipeline: ~10-15 min

**Scaling to Larger Data:**
- Use Spark cluster for preprocessing and ALS
- Batch BERT inference with GPU
- Implement approximate nearest neighbors (FAISS/Annoy) for cosine similarity
- Consider incremental ALS updates for online learning

## Docker

### Build and Run API

```bash
docker build -f docker/Dockerfile.api -t recsys-api .
docker run -p 8000:8000 recsys-api
```

### Development Container

```bash
docker build -f docker/Dockerfile.dev -t recsys-dev .
docker run -it -v $(pwd):/workspace recsys-dev bash
```

## Testing

```bash
make test
```

Tests cover:
- Ranking metrics (precision, recall, MAP, NDCG)
- ALS trainer (factor dimensions, scoring)
- BERT embedder (embedding shapes, pooling)
- Hybrid ranker (blending, candidate generation)

## Known Limitations

The current implementation is CPU-only with no GPU acceleration by default. Batch inference means it's not ideal for real-time cold-start items. Models are static with no incremental updates. The hybrid blending uses a fixed alpha parameter rather than a learned combination.

## Potential Improvements

Some ideas for future work: implement approximate nearest neighbors (FAISS/Annoy) for faster cosine search, add incremental ALS for online updates, train a meta-model to learn optimal signal combination, integrate a feature store like Feast, add A/B testing framework for online evaluation, incorporate contextual features (time, device, location), explore multi-task learning with joint ALS and embedding training, or use Ray/Dask for distributed BERT inference.

## Requirements

- Python 3.10+
- 4GB+ RAM for synthetic dataset
- ~10GB+ for Amazon Reviews subset

See `requirements.txt` for full dependencies.

## License

MIT License - feel free to use and modify for your projects.

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change. Make sure to add tests for new functionality and ensure the existing test suite passes.

## License

MIT

