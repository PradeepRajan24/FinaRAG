"""Celery application configuration."""

from celery import Celery
from kombu import Exchange, Queue
import structlog

from ..config import settings

logger = structlog.get_logger()

# Create Celery app
celery_app = Celery(
    "financial_rag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["financial_rag.workers.tasks"],
)

# Configure Celery
celery_app.conf.update(
    # Task settings
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    
    # Task execution
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_time_limit=3600,  # 1 hour hard limit
    task_soft_time_limit=3000,  # 50 minutes soft limit
    
    # Worker settings
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=100,
    
    # Result backend
    result_expires=86400,  # 24 hours
    result_backend_transport_options={"master_name": "mymaster"},
    
    # Retry settings
    task_default_retry_delay=60,  # 1 minute
    task_max_retries=3,
    
    # Queue configuration
    task_default_queue="default",
    task_queues=(
        Queue("default", Exchange("default"), routing_key="default"),
        Queue("preprocessing", Exchange("preprocessing"), routing_key="preprocessing"),
        Queue("embeddings", Exchange("embeddings"), routing_key="embeddings"),
        Queue("high_priority", Exchange("high_priority"), routing_key="high_priority"),
    ),
    
    # Task routing
    task_routes={
        "financial_rag.workers.tasks.process_document_task": {
            "queue": "preprocessing",
            "routing_key": "preprocessing",
        },
        "financial_rag.workers.tasks.generate_embeddings_task": {
            "queue": "embeddings",
            "routing_key": "embeddings",
        },
    },
)

logger.info(
    "celery_configured",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)
