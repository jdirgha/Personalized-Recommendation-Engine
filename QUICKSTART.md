# Quick Start Guide

This will get you up and running with the recommendation system.

## Prerequisites

- Python 3.10 or higher
- 4GB+ RAM
- ~5GB disk space

## Step 1: Setup Environment

```bash
cd recsys-bert-als

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Step 2: Generate Synthetic Data

```bash
python scripts/generate_synthetic.py
```

This creates ~5k users, ~2k items, and ~200k interactions in `data/raw/`.

## Step 3: Run the Complete Pipeline

```bash
# Option A: Run everything at once
bash scripts/run_all.sh

# Option B: Run step by step
python scripts/preprocess.py      # ~1-2 min
python scripts/embed_bert.py       # ~5-10 min on CPU
python scripts/train_als.py        # ~1-2 min
python scripts/train_hybrid.py     # ~1-2 min
python scripts/evaluate.py         # ~1-2 min
```

**Total time: ~10-15 minutes on a laptop**

## Step 4: Check Results

```bash
# View evaluation report
cat data/processed/metrics_report.md

# Test CLI recommendations
python scripts/recommend.py --user_id user_123 --k 10 --strategy hybrid
```

## Step 5: Launch the API or Demo

### Option A: FastAPI

```bash
# Start API server
bash scripts/serve_api.sh

# Or use make
make api
```

Visit http://127.0.0.1:8000/docs for interactive API documentation.

**Example API calls:**

```bash
# Get recommendations
curl "http://127.0.0.1:8000/users/user_123/recommendations?k=20&strategy=hybrid"

# Get item details
curl "http://127.0.0.1:8000/items/item_42"

# Health check
curl "http://127.0.0.1:8000/health"
```

### Option B: Streamlit Demo

```bash
# Start Streamlit
bash scripts/serve_streamlit.sh

# Or use make
make demo
```

Visit http://localhost:8501 for the interactive demo UI.

## Using Real Data (Optional)

To use Amazon Reviews instead of synthetic data:

```bash
# Download Amazon reviews (this may take a while)
python scripts/download_amazon_reviews.py --category Electronics --sample_size 100000

# Then run the pipeline as usual
bash scripts/run_all.sh
```

**Note:** The download URLs may need updating. Check the [Amazon Reviews dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews) for current links.

## Troubleshooting

### Issue: Out of Memory

**Solution:** Reduce dataset size in `conf/config.yaml`:

```yaml
data:
  synthetic:
    n_users: 2000      # Reduced from 5000
    n_items: 1000      # Reduced from 2000
    n_interactions: 50000  # Reduced from 200000
```

Then regenerate data: `python scripts/generate_synthetic.py`

### Issue: BERT Embedding is Slow

**Solutions:**

1. **Use a smaller model** - Edit `conf/config.yaml`:

```yaml
bert:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"  # Faster alternative
```

2. **Reduce batch size** if running out of memory:

```yaml
bert:
  batch_size: 16  # Reduced from 32
```

3. **Use GPU** if available:

```bash
python scripts/embed_bert.py --device cuda
```

### Issue: Spark Errors

**Solution:** Increase Spark memory in `conf/config.yaml`:

```yaml
spark:
  driver_memory: "2g"    # Reduced from 4g
  executor_memory: "2g"
```

### Issue: Port Already in Use

**Solution:** Change ports in `conf/config.yaml`:

```yaml
api:
  port: 8001  # Changed from 8000
```

## Docker Usage

### Build and Run API

```bash
# Build
docker build -f docker/Dockerfile.api -t recsys-api .

# Run (make sure models are trained first)
docker run -p 8000:8000 -v $(pwd)/data:/app/data recsys-api
```

### Development Container

```bash
# Build
docker build -f docker/Dockerfile.dev -t recsys-dev .

# Run interactive
docker run -it -v $(pwd):/workspace recsys-dev bash
```

### Docker Compose

```bash
cd docker
docker-compose up
```

## Next Steps

1. **Experiment with hyperparameters** - Edit `conf/config.yaml` and retrain
2. **Try different alpha values** - Adjust the ALS/content blend in the demo
3. **Customize the ranking** - Modify `src/models/hybrid_ranker.py`
4. **Add your own data** - Format your data as CSV matching the schema in `src/data/schema.py`
5. **Deploy to production** - Use the Docker images and deploy to your platform

## Architecture Overview

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   Raw Data  │─────▶│ Preprocessing │─────▶│ Spark Files │
└─────────────┘      └──────────────┘      └─────────────┘
                                                    │
                                                    ▼
                          ┌──────────────────────────────────┐
                          │    Parallel Training             │
                          ├─────────────┬───────────────────┤
                          │  ALS Model  │  BERT Embeddings  │
                          └──────┬──────┴────────┬──────────┘
                                 │                │
                                 └────┬───────────┘
                                      ▼
                             ┌─────────────────┐
                             │ Hybrid Ranking  │
                             └────────┬────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
              ┌──────────┐     ┌──────────┐     ┌──────────┐
              │ FastAPI  │     │Streamlit │     │   CLI    │
              └──────────┘     └──────────┘     └──────────┘
```

## Key Files

- **Configuration:** `conf/config.yaml`
- **Main scripts:** `scripts/*.py`
- **Core library:** `src/`
- **Tests:** `tests/`
- **API:** `src/api/app.py`
- **Demo:** `src/demo/app_streamlit.py`

## Resources

- **README.md** - Full documentation
- **Makefile** - Quick commands
- **tests/** - Unit tests (run with `pytest`)

## Getting Help

If you encounter issues:

1. Check this guide
2. Review the main README.md
3. Run tests: `pytest tests/ -v`
4. Check logs in terminal output

Enjoy building recommendations! 🎯

