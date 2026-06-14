"""SentinelFusion FastAPI application entry point.

Initializes the FastAPI application with CORS middleware, health check
endpoint, and API router includes for all backend subsystems.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-Powered OSINT Fusion Engine",
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "healthy", "version": settings.app_version}


# Router includes
from app.api.routes import auth

app.include_router(auth.router, prefix=f"{settings.api_v1_prefix}/auth", tags=["Authentication"])

from app.api.routes import pipelines

app.include_router(pipelines.router, prefix=f"{settings.api_v1_prefix}/pipelines", tags=["Pipelines"])

# WebSocket routes (mounted at root level, not under API prefix)
from app.api.websocket import router as ws_router

app.include_router(ws_router, tags=["WebSocket"])

from app.api.routes import entities, graph

app.include_router(entities.router, prefix=f"{settings.api_v1_prefix}/entities", tags=["Entities"])
app.include_router(graph.router, prefix=f"{settings.api_v1_prefix}/graph", tags=["Knowledge Graph"])

# Uncomment as routes are implemented:
# from app.api.routes import threats, intelligence, alerts
# app.include_router(threats.router, prefix=f"{settings.api_v1_prefix}/threats", tags=["Threat Scoring"])
# app.include_router(intelligence.router, prefix=f"{settings.api_v1_prefix}/intelligence", tags=["Intelligence"])
# app.include_router(alerts.router, prefix=f"{settings.api_v1_prefix}/alerts", tags=["Alerts"])
