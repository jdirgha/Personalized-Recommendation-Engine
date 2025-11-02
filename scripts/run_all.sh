#!/bin/bash

# Run complete pipeline from data generation to evaluation

set -e  # Exit on error

echo "=================================="
echo "RecSys-BERT-ALS Complete Pipeline"
echo "=================================="
echo ""

# Generate synthetic data
echo "Step 1: Generating synthetic data..."
python scripts/generate_synthetic.py
echo ""

# Preprocess
echo "Step 2: Preprocessing data..."
python scripts/preprocess.py
echo ""

# Generate BERT embeddings
echo "Step 3: Generating BERT embeddings..."
python scripts/embed_bert.py
echo ""

# Train ALS
echo "Step 4: Training ALS model..."
python scripts/train_als.py
echo ""

# Train hybrid
echo "Step 5: Building hybrid recommendations..."
python scripts/train_hybrid.py
echo ""

# Evaluate
echo "Step 6: Evaluating models..."
python scripts/evaluate.py
echo ""

echo "=================================="
echo "Pipeline complete."
echo "=================================="
echo ""
echo "Next steps:"
echo "  - View evaluation report: cat data/processed/metrics_report.md"
echo "  - Start API: make api"
echo "  - Start demo: make demo"
echo ""

