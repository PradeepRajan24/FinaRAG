#!/bin/bash
# Start Celery worker for document processing

set -e

echo "🚀 Starting Celery Worker"
echo "========================="

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Start worker with specific queues
celery -A financial_rag.workers.celery_app worker \
    --loglevel=info \
    --concurrency=4 \
    --queues=preprocessing,embeddings,default \
    --max-tasks-per-child=100 \
    --time-limit=3600 \
    --soft-time-limit=3000

echo "Worker stopped"
