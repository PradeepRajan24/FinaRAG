#!/bin/bash
set -e

echo "🚀 Financial RAG Analyzer - Quick Start"
echo "========================================"
echo ""

# Check prerequisites
echo "📋 Checking prerequisites..."

if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.11+"
    exit 1
fi

if ! command -v docker &> /dev/null; then
    echo "❌ Docker not found. Please install Docker Desktop"
    exit 1
fi

if ! command -v poetry &> /dev/null; then
    echo "⚠️  Poetry not found. Installing..."
    curl -sSL https://install.python-poetry.org | python3 -
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "✅ Prerequisites OK"
echo ""

# Setup environment
echo "🔧 Setting up environment..."

if [ ! -f .env ]; then
    cp .env.example .env
    echo "📝 Created .env file - please edit with your API keys"
    echo ""
    read -p "Press Enter after you've added your OPENAI_API_KEY to .env..."
fi

# Install dependencies
echo "📦 Installing dependencies..."
poetry install

# Start infrastructure
echo "🐳 Starting Docker services..."
docker-compose up -d

echo "⏳ Waiting for services to be ready..."
sleep 10

# Check services
echo "🔍 Checking services..."
docker-compose ps

# Run migrations
echo "🗄️  Running database migrations..."
poetry run alembic upgrade head

# Create MinIO bucket
echo "🪣 Setting up MinIO bucket..."
docker-compose exec -T minio mc alias set local http://localhost:9000 minioadmin minioadmin 2>/dev/null || true
docker-compose exec -T minio mc mb local/financial-documents 2>/dev/null || true

echo ""
echo "✅ Setup complete!"
echo ""
echo "📚 Next steps:"
echo "  1. Start the API server:"
echo "     make run"
echo "     or: poetry run python -m financial_rag.api.main"
echo ""
echo "  2. Access the API:"
echo "     http://localhost:8000"
echo "     API docs: http://localhost:8000/docs"
echo ""
echo "  3. Access MinIO console:"
echo "     http://localhost:9001"
echo "     Login: minioadmin / minioadmin"
echo ""
echo "  4. Run tests:"
echo "     make test"
echo ""
echo "📖 For detailed setup instructions, see SETUP.md"
echo ""
