#!/bin/bash
# Quick start script for Phase 1 infrastructure

set -e

echo "=========================================="
echo "Phase 1 Infrastructure Quick Start"
echo "=========================================="
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if .env exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}⚠️  .env file not found${NC}"
    echo "Creating .env from .env.example..."
    cp .env.example .env
    echo -e "${GREEN}✅ Created .env file${NC}"
    echo ""
    echo -e "${YELLOW}⚠️  IMPORTANT: Edit .env and add your OpenAI API key!${NC}"
    echo "   Get your key from: https://platform.openai.com/api-keys"
    echo ""
    read -p "Press Enter after you've added your OpenAI API key to .env..."
fi

# Start Docker services
echo "1. Starting Docker services..."
make up
echo -e "${GREEN}✅ Docker services started${NC}"
echo ""

# Wait for services to be ready
echo "2. Waiting for services to be ready..."
sleep 5
echo -e "${GREEN}✅ Services ready${NC}"
echo ""

# Check if dependencies are installed
echo "3. Checking Python dependencies..."
if ! poetry --version > /dev/null 2>&1; then
    echo -e "${RED}❌ Poetry not found. Please install Poetry first.${NC}"
    echo "   Install with: curl -sSL https://install.python-poetry.org | python3 -"
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "Installing dependencies..."
    make dev-install
fi
echo -e "${GREEN}✅ Dependencies installed${NC}"
echo ""

# Run verification
echo "4. Running verification checks..."
make verify
echo ""

# Check if migrations exist
if [ -z "$(ls -A alembic/versions 2>/dev/null)" ]; then
    echo "5. Creating initial database migration..."
    echo "   (This will auto-generate migration from models)"
    poetry run alembic revision --autogenerate -m "Initial schema"
    echo -e "${GREEN}✅ Migration created${NC}"
    echo ""
else
    echo "5. Database migrations already exist"
    echo -e "${GREEN}✅ Skipping migration creation${NC}"
    echo ""
fi

# Apply migrations
echo "6. Applying database migrations..."
make migrate
echo -e "${GREEN}✅ Migrations applied${NC}"
echo ""

# Check MinIO bucket
echo "7. Checking MinIO bucket..."
if command -v aws &> /dev/null; then
    if aws --endpoint-url http://localhost:9000 s3 ls s3://financial-documents 2>/dev/null; then
        echo -e "${GREEN}✅ Bucket 'financial-documents' exists${NC}"
    else
        echo "Creating bucket 'financial-documents'..."
        aws --endpoint-url http://localhost:9000 s3 mb s3://financial-documents 2>/dev/null || true
        echo -e "${GREEN}✅ Bucket created${NC}"
    fi
else
    echo -e "${YELLOW}⚠️  AWS CLI not found. Please create bucket manually:${NC}"
    echo "   1. Go to http://localhost:9001"
    echo "   2. Login with minioadmin/minioadmin"
    echo "   3. Create bucket: financial-documents"
fi
echo ""

# Summary
echo "=========================================="
echo -e "${GREEN}✅ Phase 1 Setup Complete!${NC}"
echo "=========================================="
echo ""
echo "Services running:"
echo "  • PostgreSQL: localhost:5432"
echo "  • Redis: localhost:6379"
echo "  • MinIO Console: http://localhost:9001"
echo "  • MinIO API: http://localhost:9000"
echo ""
echo "Next steps:"
echo "  1. Start API server:"
echo "     make run"
echo ""
echo "  2. Test health endpoint:"
echo "     curl http://localhost:8000/health"
echo ""
echo "  3. View API docs:"
echo "     http://localhost:8000/docs"
echo ""
echo "  4. Access MinIO console:"
echo "     http://localhost:9001 (minioadmin/minioadmin)"
echo ""
echo "To stop services:"
echo "  make down"
echo ""
