#!/bin/bash

# Start FastAPI server

echo "Starting FastAPI server..."
echo "API will be available at http://127.0.0.1:8000"
echo "API docs: http://127.0.0.1:8000/docs"
echo ""

# Run uvicorn
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

