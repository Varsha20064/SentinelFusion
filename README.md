# SentinelFusion

**AI-Powered Open Source Intelligence Fusion Engine**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-336791.svg)](https://www.postgresql.org)
[![Neo4j 5](https://img.shields.io/badge/Neo4j-5-008CC1.svg)](https://neo4j.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

SentinelFusion is an AI-powered intelligence platform that **automatically collects, correlates, and analyzes open-source intelligence (OSINT) data** from multiple sources. It extracts entities, resolves identities across sources, builds a knowledge graph of relationships, applies threat scoring with temporal decay, leverages LLM-based reasoning for threat assessment, and generates real-time alerts for intelligence analysts.

The system ingests data from **news feeds, social media, flight tracking (ADS-B), and maritime tracking (AIS)**, then processes it through an event-driven pipeline that transforms raw data into actionable intelligence.

---

## Problem Statement

Intelligence analysts spend **hours manually correlating information** from disparate open-source feeds — scanning news articles, monitoring social media, tracking flights and vessels, and attempting to identify connections between entities across these sources.

SentinelFusion automates this entire workflow:
- Continuously ingests from multiple OSINT sources
- Extracts and resolves entities across all data streams
- Builds and maintains a live knowledge graph
- Computes explainable threat scores
- Generates LLM-powered intelligence reports
- Delivers real-time alerts when suspicious patterns emerge

---

## Key Features

| Feature | Description |
|---------|-------------|
| 📰 **News Ingestion** | RSS/Atom feed polling with content deduplication and configurable intervals |
| 📱 **Social Media Monitoring** | Multi-platform collection with rate limiting and backoff strategies |
| ✈️ **Flight Tracking** | ADS-B data ingestion with geofencing, route deviation, and signal loss detection |
| 🚢 **Maritime Tracking** | AIS vessel tracking with dark vessel detection and route anomaly analysis |
| 🔍 **Entity Extraction** | SpaCy NER with domain-specific patterns for persons, organizations, vessels, aircraft |
| 🔗 **Entity Resolution** | Sentence Transformer embeddings + pgvector similarity for cross-source identity resolution |
| 🕸️ **Knowledge Graph** | Neo4j-powered relationship management with confidence scoring and staleness tracking |
| ⚠️ **Threat Scoring** | Weighted multi-indicator scoring with temporal decay and explainable breakdowns |
| 🤖 **LLM Reasoning** | LangGraph-orchestrated reasoning with OpenAI for intelligence report generation |
| 🔔 **Alert Generation** | Rule-based alert engine with escalation chains and WebSocket delivery (<10s latency) |
| 📊 **Intelligence Dashboard** | Next.js real-time dashboard with knowledge graph visualization and entity exploration |

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Data Sources"]
        NEWS[News RSS/Atom]
        SOCIAL[Social Media]
        FLIGHT[Flight ADS-B]
        MARITIME[Maritime AIS]
    end

    subgraph Ingestion["Ingestion Layer"]
        INGEST[Celery Workers]
    end

    subgraph Processing["Processing Pipeline"]
        EXTRACT[Entity Extraction]
        RESOLVE[Entity Resolution]
        GRAPH[Knowledge Graph]
        SCORE[Threat Scoring]
        LLM[LLM Reasoning]
    end

    subgraph Output["Output Layer"]
        ALERTS[Alert Generation]
        DASHBOARD[Intelligence Dashboard]
        REPORTS[Intelligence Reports]
    end

    NEWS --> INGEST
    SOCIAL --> INGEST
    FLIGHT --> INGEST
    MARITIME --> INGEST

    INGEST --> EXTRACT
    EXTRACT --> RESOLVE
    RESOLVE --> GRAPH
    GRAPH --> SCORE
    SCORE --> LLM
    LLM --> ALERTS
    ALERTS --> DASHBOARD
    LLM --> REPORTS
    SCORE --> DASHBOARD
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | FastAPI, Python 3.11+, Pydantic v2 |
| **Frontend** | Next.js 14, TypeScript, Tailwind CSS |
| **Database** | PostgreSQL 16 with pgvector extension |
| **Graph DB** | Neo4j 5 (Community Edition + APOC) |
| **Cache / Queue** | Redis 7, Celery (6 specialized queues) |
| **AI / ML** | SpaCy (en_core_web_trf), Sentence Transformers (all-MiniLM-L6-v2), LangGraph, OpenAI GPT-4 |
| **Auth** | JWT (access + refresh tokens), RBAC (Admin/Analyst/Viewer) |
| **Infrastructure** | Docker Compose, Alembic migrations |
| **Real-time** | WebSocket (LISTEN/NOTIFY via PostgreSQL) |

---

## Quick Start

### Prerequisites

- Docker & Docker Compose v2+
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/Varsha20064/SentinelFusion.git
cd SentinelFusion

# Copy environment variables
cp .env.example .env

# Start all services with Docker Compose
docker-compose up -d

# Run database migrations
docker-compose exec backend alembic upgrade head

# Access the services
# Backend API:    http://localhost:8000
# Dashboard:      http://localhost:3000
# Neo4j Browser:  http://localhost:7474
# API Docs:       http://localhost:8000/docs
```

### Verify Deployment

```bash
# Check all services are healthy
docker-compose ps

# Test API health
curl http://localhost:8000/docs
```

---

## Project Structure

```
SentinelFusion/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── routes/          # REST API endpoints
│   │   │   │   ├── auth.py      # Authentication (login, refresh, logout)
│   │   │   │   ├── entities.py  # Entity CRUD, search, merge
│   │   │   │   ├── graph.py     # Knowledge graph queries & export
│   │   │   │   └── pipelines.py # Pipeline management & health
│   │   │   ├── deps.py          # Dependency injection
│   │   │   └── websocket.py     # WebSocket real-time channels
│   │   ├── core/                # Configuration, DB, security, Redis
│   │   ├── models/              # SQLAlchemy ORM models
│   │   ├── schemas/             # Pydantic request/response schemas
│   │   ├── services/            # Business logic layer
│   │   │   ├── alerts/          # Alert generation & delivery
│   │   │   ├── extraction/      # NER entity extraction
│   │   │   ├── ingestion/       # Source-specific collectors
│   │   │   ├── llm/             # LangGraph reasoning engine
│   │   │   ├── resolution/      # Entity resolution & merge
│   │   │   └── scoring/         # Threat score computation
│   │   ├── workers/             # Celery task definitions
│   │   └── main.py              # FastAPI application entry point
│   ├── alembic/                 # Database migrations
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/                    # Next.js 14 dashboard
├── docker-compose.yml           # Full-stack orchestration
├── .env.example                 # Environment variable template
└── .kiro/specs/                 # Feature specifications
```

---

## API Endpoints

### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/auth/login` | Authenticate and get tokens |
| `POST` | `/api/auth/refresh` | Refresh access token |
| `POST` | `/api/auth/logout` | Revoke access token |
| `GET` | `/api/auth/me` | Get current user profile |

### Entities

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/entities` | Search/list entities (filter by name, type, score, bbox) |
| `GET` | `/api/entities/{id}` | Get entity profile with provenance |
| `GET` | `/api/entities/{id}/relationships` | Get entity relationships from graph |
| `GET` | `/api/entities/{id}/timeline` | Get 90-day activity timeline |
| `GET` | `/api/entities/{id}/threat-score` | Get threat score with explanation |
| `POST` | `/api/entities/merge` | Analyst-confirmed entity merge |
| `GET` | `/api/entities/review-queue` | Get entities pending review |

### Knowledge Graph

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/graph/subgraph` | Get subgraph (1-3 hops, up to 5000 nodes) |
| `GET` | `/api/graph/search` | Pattern-based graph search |
| `GET` | `/api/graph/export` | Export to JSON-LD or GraphML (up to 100K nodes) |
| `GET` | `/api/graph/stats` | Graph statistics |

### Pipelines

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/pipelines` | List all pipelines |
| `POST` | `/api/pipelines` | Create pipeline (Admin) |
| `GET` | `/api/pipelines/{id}` | Get pipeline details |
| `PUT` | `/api/pipelines/{id}` | Update pipeline config (Admin) |
| `DELETE` | `/api/pipelines/{id}` | Disable pipeline (Admin) |
| `GET` | `/api/pipelines/health` | Pipeline health status |
| `GET` | `/api/pipelines/metrics` | Throughput & latency metrics |

### WebSocket Channels

| Endpoint | Channel | Events |
|----------|---------|--------|
| `ws://host/ws/alerts?token=JWT` | Alerts | New alerts, status changes, escalations |
| `ws://host/ws/entities?token=JWT` | Entities | Entity creation, updates, merges, score changes |
| `ws://host/ws/graph?token=JWT` | Graph | New nodes, new edges, relationship reinforcement |

---

## Event-Driven Pipeline

SentinelFusion uses Celery with **6 specialized queues** for the intelligence processing pipeline:

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│  ingestion  │────▶│  extraction  │────▶│  resolution  │
│   queue     │     │    queue     │     │    queue     │
└─────────────┘     └──────────────┘     └──────────────┘
                                                │
                    ┌──────────────┐     ┌──────▼───────┐
                    │   scoring    │◀────│    graph     │
                    │    queue     │     │    queue     │
                    └──────┬───────┘     └──────────────┘
                           │
                    ┌──────▼───────┐
                    │    alerts    │
                    │    queue     │
                    └──────────────┘
```

**Pipeline Flow:**
1. **Ingestion** — Collects raw data from configured sources (news, social, flight, maritime)
2. **Extraction** — Runs SpaCy NER + domain patterns to extract entity mentions
3. **Resolution** — Computes embeddings, queries pgvector for matches, resolves or creates entities
4. **Graph** — Upserts nodes/edges in Neo4j, manages relationship confidence and staleness
5. **Scoring** — Computes weighted threat scores with temporal decay
6. **Alerts** — Evaluates alert rules, generates alerts, delivers via WebSocket

Each stage chains to the next using Celery task signatures, ensuring reliable exactly-once processing with automatic retry on failure.

---

## Testing

```bash
# Enter the backend directory
cd backend

# Install development dependencies
pip install -e ".[dev]"

# Run all tests
pytest app/tests/ -v

# Run with coverage report
pytest app/tests/ -v --cov=app --cov-report=term-missing

# Run specific test modules
pytest app/tests/test_entity_extraction.py -v
pytest app/tests/test_threat_scoring.py -v
pytest app/tests/test_entity_resolution.py -v
```

---

## Environment Variables

See [`.env.example`](.env.example) for the complete template. Key variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql+asyncpg://postgres:postgres@postgres:5432/sentinel_fusion` |
| `NEO4J_URI` | Neo4j Bolt connection | `bolt://neo4j:7687` |
| `REDIS_URL` | Redis connection | `redis://redis:6379/0` |
| `CELERY_BROKER_URL` | Celery broker (Redis) | `redis://redis:6379/1` |
| `JWT_SECRET_KEY` | JWT signing secret | `change-me-in-production` |
| `OPENAI_API_KEY` | OpenAI API key for LLM reasoning | _(required for LLM features)_ |
| `OPENAI_MODEL` | OpenAI model to use | `gpt-4` |
| `SPACY_MODEL` | SpaCy NLP model | `en_core_web_trf` |
| `EMBEDDING_MODEL` | Sentence Transformer model | `all-MiniLM-L6-v2` |
| `ENTITY_RESOLUTION_THRESHOLD` | Similarity threshold for resolution | `0.85` |
| `THREAT_SCORE_CRITICAL_THRESHOLD` | Score threshold for critical alerts | `80` |

---

## Contributing

Contributions are welcome! Please follow these guidelines:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'feat: Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Development Setup

```bash
# Backend development (without Docker)
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the API server locally
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Code Style

- Python: Ruff for linting and formatting
- TypeScript: ESLint + Prettier
- Commit messages: [Conventional Commits](https://www.conventionalcommits.org/)

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/) — High-performance async Python web framework
- [Next.js](https://nextjs.org/) — React framework for the intelligence dashboard
- [Neo4j](https://neo4j.com/) — Graph database for relationship modeling
- [SpaCy](https://spacy.io/) — Industrial-strength NLP for entity extraction
- [Sentence Transformers](https://www.sbert.net/) — Semantic embeddings for entity resolution
- [LangGraph](https://github.com/langchain-ai/langgraph) — LLM orchestration for reasoning workflows
- [Celery](https://docs.celeryq.dev/) — Distributed task queue for pipeline processing
- [pgvector](https://github.com/pgvector/pgvector) — Vector similarity search in PostgreSQL
