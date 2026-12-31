#!/usr/bin/env python3
"""Verify Phase 1 infrastructure is working correctly."""

import sys
import asyncio
from typing import Dict, Any


def check_imports() -> Dict[str, Any]:
    """Check if all required modules can be imported."""
    results = {}
    
    try:
        import fastapi
        results["fastapi"] = {"status": "✅", "version": fastapi.__version__}
    except ImportError as e:
        results["fastapi"] = {"status": "❌", "error": str(e)}
    
    try:
        import sqlalchemy
        results["sqlalchemy"] = {"status": "✅", "version": sqlalchemy.__version__}
    except ImportError as e:
        results["sqlalchemy"] = {"status": "❌", "error": str(e)}
    
    try:
        import redis
        results["redis"] = {"status": "✅", "version": redis.__version__}
    except ImportError as e:
        results["redis"] = {"status": "❌", "error": str(e)}
    
    try:
        import boto3
        results["boto3"] = {"status": "✅", "version": boto3.__version__}
    except ImportError as e:
        results["boto3"] = {"status": "❌", "error": str(e)}
    
    try:
        from src.financial_rag import __version__
        results["financial_rag"] = {"status": "✅", "version": __version__}
    except ImportError as e:
        results["financial_rag"] = {"status": "❌", "error": str(e)}
    
    return results


def check_postgres() -> Dict[str, Any]:
    """Check PostgreSQL connection."""
    try:
        import psycopg2
        from src.financial_rag.config import settings
        
        # Parse connection string
        db_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
        
        import psycopg2
        conn = psycopg2.connect(db_url)
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        
        return {"status": "✅", "version": version.split()[0:2]}
    except Exception as e:
        return {"status": "❌", "error": str(e)}


def check_redis() -> Dict[str, Any]:
    """Check Redis connection."""
    try:
        import redis
        from src.financial_rag.config import settings
        
        r = redis.from_url(settings.redis_url)
        r.ping()
        info = r.info("server")
        
        return {
            "status": "✅",
            "version": info.get("redis_version"),
            "uptime_days": info.get("uptime_in_days")
        }
    except Exception as e:
        return {"status": "❌", "error": str(e)}


def check_minio() -> Dict[str, Any]:
    """Check MinIO connection."""
    try:
        import boto3
        from botocore.exceptions import ClientError
        from src.financial_rag.config import settings
        
        if not settings.enable_s3_storage:
            return {"status": "⚠️", "message": "S3 storage disabled in config"}
        
        s3_client = boto3.client(
            's3',
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region
        )
        
        # List buckets
        response = s3_client.list_buckets()
        buckets = [b['Name'] for b in response['Buckets']]
        
        # Check if required bucket exists
        bucket_exists = settings.s3_bucket_name in buckets
        
        return {
            "status": "✅" if bucket_exists else "⚠️",
            "buckets": buckets,
            "required_bucket": settings.s3_bucket_name,
            "bucket_exists": bucket_exists
        }
    except Exception as e:
        return {"status": "❌", "error": str(e)}


def check_env_file() -> Dict[str, Any]:
    """Check if .env file exists and has required variables."""
    import os
    from pathlib import Path
    
    env_path = Path(".env")
    
    if not env_path.exists():
        return {"status": "❌", "error": ".env file not found"}
    
    required_vars = [
        "DATABASE_URL",
        "REDIS_URL",
        "OPENAI_API_KEY",
    ]
    
    missing = []
    for var in required_vars:
        if not os.getenv(var):
            missing.append(var)
    
    if missing:
        return {
            "status": "⚠️",
            "message": f"Missing environment variables: {', '.join(missing)}"
        }
    
    return {"status": "✅", "message": "All required variables present"}


def main():
    """Run all checks."""
    print("=" * 60)
    print("Phase 1 Infrastructure Verification")
    print("=" * 60)
    print()
    
    # Check imports
    print("1. Checking Python Dependencies...")
    imports = check_imports()
    for name, result in imports.items():
        status = result.get("status")
        if status == "✅":
            version = result.get("version", "unknown")
            print(f"   {status} {name}: {version}")
        else:
            error = result.get("error", "unknown error")
            print(f"   {status} {name}: {error}")
    print()
    
    # Check .env file
    print("2. Checking Environment Configuration...")
    env_result = check_env_file()
    print(f"   {env_result['status']} .env file: {env_result.get('message', env_result.get('error'))}")
    print()
    
    # Check PostgreSQL
    print("3. Checking PostgreSQL Connection...")
    pg_result = check_postgres()
    if pg_result["status"] == "✅":
        print(f"   {pg_result['status']} PostgreSQL: {' '.join(pg_result['version'])}")
    else:
        print(f"   {pg_result['status']} PostgreSQL: {pg_result['error']}")
    print()
    
    # Check Redis
    print("4. Checking Redis Connection...")
    redis_result = check_redis()
    if redis_result["status"] == "✅":
        print(f"   {redis_result['status']} Redis: v{redis_result['version']} (uptime: {redis_result['uptime_days']} days)")
    else:
        print(f"   {redis_result['status']} Redis: {redis_result['error']}")
    print()
    
    # Check MinIO
    print("5. Checking MinIO/S3 Connection...")
    minio_result = check_minio()
    if minio_result["status"] == "✅":
        print(f"   {minio_result['status']} MinIO: Connected")
        print(f"      Buckets: {', '.join(minio_result['buckets'])}")
        print(f"      Required bucket '{minio_result['required_bucket']}': {'Found' if minio_result['bucket_exists'] else 'NOT FOUND'}")
    elif minio_result["status"] == "⚠️":
        print(f"   {minio_result['status']} MinIO: {minio_result.get('message', 'Warning')}")
    else:
        print(f"   {minio_result['status']} MinIO: {minio_result['error']}")
    print()
    
    # Summary
    print("=" * 60)
    all_checks = [imports, {"env": env_result}, {"postgres": pg_result}, {"redis": redis_result}, {"minio": minio_result}]
    
    failed = sum(1 for check in all_checks for v in (check.values() if isinstance(check, dict) else [check]) if isinstance(v, dict) and v.get("status") == "❌")
    warnings = sum(1 for check in all_checks for v in (check.values() if isinstance(check, dict) else [check]) if isinstance(v, dict) and v.get("status") == "⚠️")
    
    if failed == 0 and warnings == 0:
        print("✅ All checks passed! Phase 1 infrastructure is ready.")
        return 0
    elif failed == 0:
        print(f"⚠️  All critical checks passed, but {warnings} warning(s) found.")
        return 0
    else:
        print(f"❌ {failed} check(s) failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
