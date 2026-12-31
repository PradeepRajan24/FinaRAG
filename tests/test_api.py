"""API endpoint tests."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_check(client: AsyncClient):
    """Test health check endpoint."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "services" in data


@pytest.mark.asyncio
async def test_analyze_not_implemented(client: AsyncClient):
    """Test analyze endpoint (not yet implemented)."""
    response = await client.post(
        "/api/v1/analyze",
        json={
            "query": "Analyze AAPL Q3 2024",
            "company": "AAPL",
            "fiscal_quarter": "Q3-2024",
        },
    )
    assert response.status_code == 501
