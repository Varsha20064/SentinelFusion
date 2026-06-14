# Implementation Plan: SentinelFusion AI-Powered OSINT Fusion Engine

## Overview

This implementation plan breaks down the SentinelFusion system into incremental coding tasks across backend (Python/FastAPI), frontend (Next.js/TypeScript), and infrastructure layers. Each task builds on previous tasks, ensuring no orphaned code. The system uses an event-driven architecture with Celery workers for asynchronous processing, PostgreSQL + Neo4j for dual-database storage, and real-time WebSocket updates to the analyst dashboard.

## Tasks

- [x] 1. Project scaffolding and infrastructure setup
  - [x] 1.1 Initialize Python backend project structure
    - Create the FastAPI project with directory layout: `backend/app/{api,models,services,workers,schemas,core,tests}/`
    - Set up `pyproject.toml` with dependencies: fastapi, uvicorn, sqlalchemy, asyncpg, celery, redis, spacy, sentence-transformers, langchain, langgraph, openai, neo4j, pydantic, python-jose, passlib, hypothesis
    - Create `backend/app/core/config.py` with Pydantic Settings for all environment variables (database URLs, Redis URL, JWT secret, OpenAI key, Neo4j credentials)
    - Create `backend/app/main.py` with FastAPI app initialization, CORS middleware, and router includes
    - _Requirements: 12.1, 12.3_

  - [x] 1.2 Initialize Next.js frontend project structure
    - Create Next.js 14 App Router project in `frontend/` with TypeScript
    - Install dependencies: cytoscape, d3, socket.io-client (or native WebSocket), tailwindcss, shadcn/ui
    - Set up directory layout: `frontend/src/app/`, `frontend/src/components/`, `frontend/src/lib/`, `frontend/src/hooks/`, `frontend/src/types/`
    - Create base layout with authentication wrapper and navigation shell
    - _Requirements: 11.1, 11.2_

  - [x] 1.3 Set up Docker Compose for local development
    - Create `docker-compose.yml` with services: PostgreSQL (with pgvector extension), Neo4j, Redis, FastAPI backend, Celery workers, Next.js frontend
    - Create Dockerfiles for backend and frontend
    - Configure environment variable files and networking between services
    - _Requirements: 12.1_

- [x] 2. Database schema and migrations
  - [x] 2.1 Create PostgreSQL schema migrations
    - Set up Alembic for migration management in `backend/alembic/`
    - Create initial migration with all tables: `ingested_records`, `social_media_posts`, `flight_positions`, `flight_routes`, `vessel_positions`, `vessel_voyages`, `entity_mentions`, `canonical_entities`, `entity_provenance`, `threat_scores`, `threat_score_history`, `alerts`, `alert_audit_trail`, `intelligence_reports`, `users`, `audit_log`, `ingestion_pipelines`
    - Enable pgvector extension and create vector columns on `entity_mentions` and `canonical_entities`
    - Create all indexes including IVFFlat indexes for embedding vectors
    - _Requirements: 1.3, 2.3, 3.2, 4.2, 5.3, 6.1, 7.1, 8.1, 10.1, 12.1, 14.4_

  - [x] 2.2 Create SQLAlchemy ORM models
    - Create `backend/app/models/` with model files for each table: `ingested_record.py`, `social_media_post.py`, `flight_position.py`, `vessel_position.py`, `entity_mention.py`, `canonical_entity.py`, `threat_score.py`, `alert.py`, `intelligence_report.py`, `user.py`, `ingestion_pipeline.py`
    - Implement relationships, constraints, and column types matching the schema
    - Create `backend/app/models/base.py` with declarative base and common mixins (timestamped mixin)
    - _Requirements: 1.3, 2.3, 3.2, 4.2, 5.3, 6.1_

  - [x] 2.3 Set up Neo4j constraints and indexes
    - Create `backend/app/core/neo4j_setup.py` with async Neo4j driver initialization
    - Implement schema setup function that creates uniqueness constraints on `Entity.entity_id` and indexes on `entity_type`, `threat_score`
    - Create connection pool configuration and health check utility
    - _Requirements: 7.1, 7.6_

  - [x] 2.4 Create database connection utilities
    - Implement `backend/app/core/database.py` with async SQLAlchemy session factory and dependency injection
    - Implement `backend/app/core/redis.py` with Redis connection pool for Celery and caching
    - Implement `backend/app/core/neo4j_client.py` with async Neo4j session management
    - _Requirements: 12.1_

- [x] 3. Authentication and access control
  - [x] 3.1 Implement JWT authentication system
    - Create `backend/app/core/security.py` with JWT token creation (configurable TTL 15min–24h, default 60min), verification, and revocation
    - Implement password hashing with passlib (bcrypt)
    - Create `backend/app/api/deps.py` with FastAPI dependency for extracting and validating JWT from request headers
    - Implement token refresh endpoint logic
    - _Requirements: 14.1, 14.2_

  - [x] 3.2 Implement RBAC middleware and user management
    - Create `backend/app/core/rbac.py` with role-based permission checking (Admin, Analyst, Viewer roles)
    - Implement role-checking decorator/dependency that returns 403 for insufficient permissions
    - Create `backend/app/api/routes/auth.py` with endpoints: POST `/auth/login`, POST `/auth/refresh`, POST `/auth/logout`, GET `/auth/me`
    - Implement IP-based rate limiting: block after 5 failed attempts in 10 minutes for 15 minutes
    - _Requirements: 14.3, 14.5_

  - [x] 3.3 Implement audit logging
    - Create `backend/app/services/audit_service.py` with functions to record audit entries for sensitive actions
    - Implement audit log middleware that captures analyst identity, action type, affected resources, and timestamps
    - Wire audit logging into entity merge, alert acknowledgment, and pipeline configuration endpoints
    - _Requirements: 14.4_

  - [ ]* 3.4 Write unit tests for authentication and RBAC
    - Test JWT creation, validation, expiry, and revocation
    - Test role-based access control for each role (Admin, Analyst, Viewer)
    - Test IP rate limiting (5 failed attempts → 15-minute block)
    - Test audit log recording for sensitive actions
    - _Requirements: 14.1, 14.2, 14.3, 14.5_

- [x] 4. Checkpoint - Core infrastructure verification
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Data parsing and serialization layer
  - [x] 5.1 Implement data format parsers
    - Create `backend/app/services/parsers/` with modules: `json_parser.py`, `xml_parser.py`, `csv_parser.py`
    - Implement JSON schema validation for ingested records
    - Implement RSS/Atom XML parsing with lxml for news feeds
    - Implement CSV parsing with column count validation
    - Handle encoding detection: default to UTF-8 when encoding is undeclared or unsupported
    - _Requirements: 13.1, 13.5, 13.7_

  - [x] 5.2 Implement serialization and internal data models
    - Create `backend/app/schemas/` with Pydantic models for all internal data representations: `NormalizedRecord`, `FlightPosition`, `VesselPosition`, `EntityMention`, `CanonicalEntity`
    - Implement JSON serialization to UTF-8 with max 5MB payload size enforcement
    - Implement round-trip fidelity: parse → serialize → re-parse produces identical output
    - _Requirements: 13.2, 13.4_

  - [x] 5.3 Implement batch processing error handling
    - Create `backend/app/services/parsers/batch_processor.py` with consecutive failure tracking
    - Implement logic to halt batch after 1,000 consecutive parse failures and emit error notification
    - Implement per-record error logging with raw input reference
    - _Requirements: 13.5, 13.6_

  - [ ]* 5.4 Write property test for data round-trip fidelity
    - **Property 1: Data Ingestion Round-Trip Fidelity**
    - Generate random valid data model objects, serialize to JSON, parse back, and verify field-level equality
    - **Validates: Requirements 13.4**

  - [ ]* 5.5 Write property test for flight position validation
    - **Property 10: Flight Position Validation Invariant**
    - Generate random position data with valid/invalid coordinates, verify accept/reject behavior
    - **Validates: Requirements 3.2, 3.3**

- [x] 6. Ingestion Engine - News and Social Media
  - [x] 6.1 Implement news feed collector
    - Create `backend/app/services/ingestion/news_collector.py` with RSS/Atom feed polling
    - Implement configurable poll interval (1–60 minutes, default 5 minutes)
    - Extract title (≤500 chars), body text (≤100,000 chars, HTML stripped), publication date, source URL, author
    - Store articles in PostgreSQL with unique ID, ingestion timestamp, source reliability rating (1–5)
    - _Requirements: 1.1, 1.2, 1.3, 1.6_

  - [x] 6.2 Implement news deduplication and retry logic
    - Create `backend/app/services/ingestion/duplicate_detector.py` with URL and content hash (SHA-256) deduplication
    - Implement exponential backoff retry: start 1s, max 5 attempts, cap 60s
    - Implement feed unavailability handling: after 5 failed retries, mark feed disabled and emit alert
    - _Requirements: 1.4, 1.5, 1.7_

  - [x] 6.3 Implement social media collector
    - Create `backend/app/services/ingestion/social_media_collector.py` with multi-platform support
    - Implement keyword/account monitoring (up to 500 keywords, 1,000 accounts)
    - Extract post text (≤50,000 chars), author handle, timestamp, engagement metrics, media URLs (up to 20)
    - Store with platform identifier and post ID, deduplicate on (platform, platform_post_id)
    - _Requirements: 2.1, 2.2, 2.3_

  - [x] 6.4 Implement social media rate limiting and token refresh
    - Implement request queue (up to 10,000 pending) with rate limit window reset handling
    - Implement token refresh retry: 3 attempts at 10-second intervals
    - Implement engagement metric tracking for posts within last 7 days at configurable interval (default 15 min)
    - _Requirements: 2.4, 2.5, 2.6_

  - [ ]* 6.5 Write property test for duplicate detection idempotence
    - **Property 6: Duplicate Detection Idempotence**
    - Generate articles with same URL/hash, ingest multiple times, verify single stored record
    - **Validates: Requirements 1.5**

- [x] 7. Ingestion Engine - Flight and Maritime Tracking
  - [x] 7.1 Implement flight tracking collector
    - Create `backend/app/services/ingestion/flight_tracker.py` with ADS-B data collection
    - Support up to 500 aircraft identifiers and 20 geographic bounding boxes
    - Poll at ≤30 second intervals
    - Validate position data: lat [-90,90], lon [-180,180], alt [0,60000]ft, heading [0,360]°, velocity [0,2000]kt
    - Discard invalid positions with logging; store valid positions in PostgreSQL
    - _Requirements: 3.1, 3.2, 3.3_

  - [x] 7.2 Implement flight event detection
    - Implement bounding box entry/exit detection with direction, box ID, and crossing timestamp
    - Implement signal-lost flagging after 5 minutes of no data
    - Implement route computation: after ≥10 positions spanning ≥50 NM, compute departure, destination, and up to 100 waypoints
    - Implement ADS-B source unavailability detection (>60s) with retry at 30s intervals (max 10 attempts)
    - _Requirements: 3.4, 3.5, 3.6, 3.7_

  - [x] 7.3 Implement maritime tracking collector
    - Create `backend/app/services/ingestion/maritime_tracker.py` with AIS data collection
    - Support up to 10,000 MMSI numbers and 100 bounding boxes
    - Poll at ≤60 second intervals
    - Store vessel MMSI, IMO, name, lat, lon, speed, course, heading, timestamp
    - Handle missing optional fields (IMO, name, speed, course, heading) by storing null
    - _Requirements: 4.1, 4.2, 4.3_

  - [x] 7.4 Implement maritime event detection and signal loss tracking
    - Implement bounding box entry/exit detection for vessels
    - Implement signal-lost status after >15 minutes of no AIS data
    - Implement dark vessel classification after ≥6 hours of signal loss with high-priority event generation
    - Implement voyage computation: after ≥10 positions and ≥30 minutes, compute departure port, destination, ETA
    - _Requirements: 4.4, 4.5, 4.6, 4.7_

  - [ ]* 7.5 Write property test for maritime signal loss state transitions
    - **Property 11: Maritime Signal Loss State Transitions**
    - Generate vessel silence durations, verify state transition ordering (active → signal_lost → dark_vessel)
    - **Validates: Requirements 4.5, 4.6**

- [x] 8. Checkpoint - Ingestion layer verification
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Entity Extraction
  - [x] 9.1 Implement SpaCy NER entity extractor
    - Create `backend/app/services/extraction/entity_extractor.py` with SpaCy v3 pipeline
    - Configure custom NER model for entity types: Person, Organization, Location, Vessel, Aircraft, Event
    - Extract entities with confidence scores, span start/end offsets
    - Flag entities with confidence < 0.5 as `low_confidence=true`
    - Store entity mentions in PostgreSQL with source record reference
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [x] 9.2 Implement co-occurrence detection
    - Create `backend/app/services/extraction/cooccurrence_detector.py`
    - Detect co-occurrence relationships within a 5-sentence context window
    - Store co-occurrence pairs with context window text and source record reference
    - _Requirements: 5.5_

  - [x] 9.3 Implement extraction pipeline worker
    - Create Celery task `backend/app/workers/extraction_worker.py`
    - Wire ingestion completion event to trigger extraction within 30 seconds for records ≤50,000 chars
    - Implement error handling: log failures with record reference, skip and continue
    - Handle records with zero extracted entities: record processing-complete status
    - _Requirements: 5.6, 5.7, 5.8_

  - [ ]* 9.4 Write property test for entity extraction confidence gating
    - **Property 14: Entity Extraction Confidence Gating**
    - Generate entities with varying confidence, verify low_confidence flag and KG insertion gating
    - **Validates: Requirements 5.4**

- [x] 10. Entity Resolution
  - [x] 10.1 Implement embedding generation and similarity search
    - Create `backend/app/services/resolution/entity_resolver.py` with Sentence Transformers (all-MiniLM-L6-v2)
    - Generate 384-dimensional embedding vectors for entity mentions
    - Implement cosine similarity search against existing canonical entity embeddings using pgvector
    - Return ranked candidate list with similarity scores
    - _Requirements: 6.1_

  - [x] 10.2 Implement resolution decision logic
    - Implement merge logic: if exactly one candidate > threshold (default 0.85), merge into that canonical entity
    - Implement flag-for-review: if multiple candidates > threshold, flag for analyst review
    - Implement create logic: if no candidates > threshold, create new canonical entity
    - Detect contradictory attributes (different nationalities, DOB, affiliations) and flag for review
    - Handle embedding generation failure: retry 3x, flag as unresolved if all fail
    - _Requirements: 6.2, 6.3, 6.4, 6.7, 6.8_

  - [x] 10.3 Implement analyst merge and provenance tracking
    - Create `backend/app/services/resolution/merge_service.py`
    - Implement analyst-confirmed merge: merge canonical entities within 5 seconds, update all references
    - Maintain provenance chain: track all source mentions, data sources, and timestamps per canonical entity
    - Create Celery task for resolution pipeline triggered after extraction
    - _Requirements: 6.5, 6.6_

  - [ ]* 10.4 Write property test for entity resolution embedding consistency
    - **Property 4: Entity Resolution Embedding Consistency**
    - Generate random entity text, verify self-similarity = 1.0 (within floating-point tolerance)
    - **Validates: Requirements 6.1**

  - [ ]* 10.5 Write property test for deterministic merge behavior
    - **Property 5: Entity Resolution Deterministic Merge**
    - Generate mentions with known similarity to one canonical entity, verify merge and provenance update
    - **Validates: Requirements 6.2, 6.6**

- [x] 11. Knowledge Graph Builder
  - [x] 11.1 Implement entity node management in Neo4j
    - Create `backend/app/services/graph/knowledge_graph_builder.py`
    - Implement `upsert_entity_node`: create/update entity nodes with entity_id, type, name, aliases, threat_score, source_count, timestamps, stale flag
    - Implement within 60 seconds of receiving new/updated canonical entity
    - Implement retry with exponential backoff (3 attempts); persist to durable queue on failure
    - Reject events with missing/invalid entity_id with error logging
    - _Requirements: 7.1, 7.6, 7.7, 7.8_

  - [x] 11.2 Implement relationship edge management
    - Implement `create_relationship`: create typed edges (associated_with, travels_with, located_at, owned_by, employed_by, communicates_with, related_to) with confidence and source references
    - Implement `reinforce_relationship`: increment weight by 1 (max 10,000), append source ref (max 500, drop oldest)
    - Implement staleness marking: set stale=true after configurable period (default 90 days, range 1–365 days)
    - _Requirements: 7.2, 7.3, 7.4, 7.5_

  - [x] 11.3 Implement Knowledge Graph Celery worker
    - Create `backend/app/workers/graph_worker.py` as Celery task
    - Wire entity resolution completion to trigger graph updates
    - Implement durable queue for failed Neo4j operations (write to PostgreSQL pending_operations table)
    - Implement queue replay mechanism on Neo4j recovery
    - _Requirements: 7.6, 7.7_

  - [ ]* 11.4 Write property test for relationship reinforcement monotonicity
    - **Property 7: Knowledge Graph Relationship Reinforcement Monotonicity**
    - Generate evidence for existing relationships, verify weight increment by exactly 1 and source reference appended
    - **Validates: Requirements 7.3**

  - [ ]* 11.5 Write property test for graph serialization round-trip
    - **Property 13: Graph Serialization Round-Trip**
    - Generate graph subgraphs, export to JSON-LD/GraphML, re-import, verify equivalence
    - **Validates: Requirements 13.3**

- [x] 12. Checkpoint - Processing pipeline verification
  - Ensure all tests pass, ask the user if questions arise.

- [x] 13. Threat Scoring Engine
  - [x] 13.1 Implement threat score computation
    - Create `backend/app/services/scoring/threat_scorer.py`
    - Implement weighted linear combination across indicator categories: behavioral_patterns, relationship_network, historical_activity, source_reliability, temporal_recency
    - Weights must sum to 100% (default: 25%, 25%, 20%, 15%, 15%)
    - Output integer score 0–100
    - Implement temporal decay: linear decay over configurable lookback window (default 90 days)
    - Assign score=0 with status "insufficient_data" when fewer than 2 indicator categories have data
    - _Requirements: 8.1, 8.2, 8.7_

  - [x] 13.2 Implement score change detection and explainability
    - Record score change events when score changes by >10 points (previous, new, timestamp, top 5 factors)
    - Implement `explain_score` endpoint returning indicator breakdown within 5 seconds
    - Implement recalculation cascade: recalculate scores for all directly connected entities within 120 seconds of new evidence
    - _Requirements: 8.3, 8.4, 8.5_

  - [x] 13.3 Implement threat threshold notification
    - When score exceeds configurable critical threshold (default 80), notify Alert_Generator within 5 seconds
    - Implement notification retry: 3 attempts at 30-second intervals if Alert_Generator unreachable
    - Log delivery failure on retry exhaustion
    - Create Celery task for scoring triggered by Knowledge Graph updates
    - _Requirements: 8.6, 8.8_

  - [ ]* 13.4 Write property test for threat score bounded range
    - **Property 2: Threat Score Bounded Range**
    - Generate random indicator values and weights summing to 100%, verify score in [0, 100] and weight sum = score
    - **Validates: Requirements 8.1, 8.2**

  - [ ]* 13.5 Write property test for insufficient data invariant
    - **Property 3: Threat Score Insufficient Data Invariant**
    - Generate entities with 0–1 indicator categories, verify score = 0 and status = "insufficient data"
    - **Validates: Requirements 8.7**

  - [ ]* 13.6 Write property test for scoring weight configuration invariant
    - **Property 15: Scoring Weight Configuration Invariant**
    - Generate weight configs summing to 100%, verify score computation matches weighted sum
    - **Validates: Requirements 8.1, 8.2**

- [x] 14. LLM Reasoning Engine
  - [x] 14.1 Implement LangGraph reasoning workflow
    - Create `backend/app/services/reasoning/llm_reasoner.py` with LangGraph directed graph
    - Implement reasoning nodes: GatherContext → IdentifyPatterns → GenerateHypotheses → EvaluateEvidence → SynthesizeReport
    - Implement conditional routing: low confidence loops back to GatherContext; sufficient confidence proceeds to SynthesizeReport
    - Support single entity assessment (≤120s) and cluster assessment (up to 25 entities, ≤300s)
    - _Requirements: 9.1, 9.7_

  - [x] 14.2 Implement Intelligence Report generation
    - Create `backend/app/schemas/intelligence_report.py` with report structure
    - Generate: situation summary, patterns, 1–10 hypotheses with confidence, evidence chains with source citations, 1–5 recommended steps
    - Implement hypothesis confidence classification: Low (1 source/single category), Medium (2–3 sources, 2+ categories), High (4+ sources, 3+ categories)
    - Include source citations referencing specific ingested record IDs and source types
    - _Requirements: 9.2, 9.3, 9.4_

  - [x] 14.3 Implement threat context auto-generation and error handling
    - Implement automatic threat context summary (≤500 words) on critical score change, covering preceding 72 hours
    - Implement OpenAI API retry: exponential backoff starting 2s, max 5 attempts
    - Queue failed requests; notify analyst via in-app alert if unresolved within 5 minutes
    - _Requirements: 9.5, 9.6_

  - [ ]* 14.4 Write property test for hypothesis confidence classification
    - **Property 9: Hypothesis Confidence Level Classification**
    - Generate hypotheses with varying source counts and categories, verify confidence level classification
    - **Validates: Requirements 9.3**

- [x] 15. Alert Generation System
  - [x] 15.1 Implement alert rule engine
    - Create `backend/app/services/alerts/alert_generator.py` with rule evaluation
    - Support trigger types: threat_score_threshold, new_relationship, geo_boundary_crossing, signal_loss, dark_vessel, llm_critical_finding
    - Create alerts with severity (Critical/High/Medium/Low), title (≤200 chars), summary (≤2000 chars), entity references, UTC timestamp
    - _Requirements: 10.1, 10.2_

  - [x] 15.2 Implement alert grouping and escalation
    - Implement alert grouping: group alerts sharing same source event ID within 60-second window into composite alert
    - Implement escalation: after configurable period (default 30 min), increase severity by one level (Low→Medium→High→Critical), re-notify; Critical stays at Critical
    - Create Celery Beat scheduled task for escalation checking
    - _Requirements: 10.4, 10.5_

  - [x] 15.3 Implement alert delivery and acknowledgment
    - Deliver alerts to Dashboard within 5 seconds via WebSocket
    - Support optional delivery to email and webhook notification channels
    - Implement acknowledge/dismiss endpoints: record analyst action, timestamp, notes (≤5000 chars) in audit trail
    - Handle rule evaluation failures: log, skip affected rule, retry next cycle
    - _Requirements: 10.3, 10.6, 10.7_

  - [ ]* 15.4 Write property test for alert severity escalation ordering
    - **Property 8: Alert Severity Escalation Ordering**
    - Generate alerts with various severities and elapsed times, verify escalation logic (Low→Med→High→Crit, Crit stays)
    - **Validates: Requirements 10.5**

  - [ ]* 15.5 Write property test for alert grouping within time window
    - **Property 12: Alert Grouping Within Time Window**
    - Generate alerts with shared source event IDs within 60-second windows, verify composite alert grouping
    - **Validates: Requirements 10.4**

- [x] 16. Checkpoint - Intelligence layer verification
  - Ensure all tests pass, ask the user if questions arise.

- [x] 17. Pipeline orchestration and monitoring
  - [x] 17.1 Implement pipeline health check and metrics endpoints
    - Create `backend/app/api/routes/pipelines.py` with REST endpoints for pipeline CRUD
    - Implement health check endpoint reporting status (active/degraded/disabled/error), last success timestamp, error count (24h rolling), collection interval
    - Implement metrics endpoint: throughput (records/min), latency (min/max/avg per cycle), error rate (% failed cycles/hour), queue depth
    - _Requirements: 12.1, 12.6_

  - [x] 17.2 Implement pipeline failure detection and auto-disable
    - Implement consecutive failure tracking: after 3 consecutive failures, generate system alert and disable pipeline
    - Require manual re-enablement via API
    - Implement connection validation and test collection (≥1 record within 30s) before activating new pipelines
    - Reject configuration with descriptive error on validation failure (connection refused, auth failure, timeout, no records)
    - _Requirements: 12.2, 12.4, 12.5_

  - [x] 17.3 Implement structured logging for ingestion operations
    - Create logging middleware/service with structured output: pipeline ID, data source, record count, processing duration (ms), success/failure, error details
    - Integrate with all ingestion workers
    - _Requirements: 12.3_

  - [x] 17.4 Implement Celery worker configuration and task routing
    - Create `backend/app/workers/celery_app.py` with Celery configuration
    - Configure task queues: ingestion, extraction, resolution, graph, scoring, alerts
    - Set up Celery Beat schedule for periodic tasks: feed polling, engagement tracking, escalation checks, staleness marking
    - Wire the complete event-driven pipeline: ingestion → extraction → resolution → graph → scoring → alerts
    - _Requirements: 12.1, 12.2_

- [x] 18. WebSocket real-time updates
  - [x] 18.1 Implement FastAPI WebSocket server
    - Create `backend/app/api/websocket.py` with WebSocket endpoint handlers
    - Implement channels: `/ws/alerts`, `/ws/entities`, `/ws/graph`
    - Implement PostgreSQL LISTEN/NOTIFY integration for detecting data changes
    - Push events through WebSocket within 10 seconds of persistence
    - Implement connection authentication (JWT validation on WebSocket connect)
    - _Requirements: 11.6, 11.7_

  - [x] 18.2 Implement WebSocket notification triggers
    - Create notification triggers in alert creation, entity updates, and graph changes
    - Implement alert status propagation: acknowledged alerts propagate to all connected sessions within 5 seconds
    - Integrate with PostgreSQL NOTIFY for cross-process event distribution
    - _Requirements: 11.6, 11.8_

- [ ] 19. REST API endpoints
  - [x] 19.1 Implement entity and graph API endpoints
    - Create `backend/app/api/routes/entities.py`: GET list/search, GET by ID with provenance, GET relationships, GET timeline, GET threat-score with explanation, POST merge, GET review-queue
    - Create `backend/app/api/routes/graph.py`: GET subgraph, GET search (pattern), GET export (JSON-LD/GraphML up to 100,000 nodes), GET stats
    - Implement search: query by name, type, attribute, score range (0–100), geographic bounding box; return up to 100 results within 2 seconds
    - _Requirements: 11.3, 11.4, 13.3_

  - [ ] 19.2 Implement threat scoring and intelligence API endpoints
    - Create `backend/app/api/routes/threats.py`: GET scores (by range), GET explain, PUT config (weight update), GET history
    - Create `backend/app/api/routes/intelligence.py`: POST report request, GET report by ID, GET threat context
    - _Requirements: 8.4, 9.1_

  - [ ] 19.3 Implement alert API endpoints
    - Create `backend/app/api/routes/alerts.py`: GET list (with filters), GET by ID, POST acknowledge, POST dismiss, GET rules, POST rules, PUT rules
    - Implement alert filtering: by severity, trigger type, entity reference, time range, acknowledgment status
    - Return up to 200 active alerts sorted by severity desc then timestamp desc
    - _Requirements: 10.1, 10.6, 11.2_

- [ ] 20. Dashboard Frontend - Core Components
  - [ ] 20.1 Implement authentication UI and session management
    - Create login page at `frontend/src/app/login/page.tsx`
    - Implement JWT token storage, refresh flow, and session expiry handling
    - Implement re-authentication prompt within 60 seconds of token expiry; redirect to login on timeout
    - Create auth context provider and protected route wrapper
    - _Requirements: 14.1, 14.6_

  - [ ] 20.2 Implement knowledge graph visualization
    - Create `frontend/src/components/KnowledgeGraphView.tsx` using Cytoscape.js
    - Render entity nodes with threat score color coding (green→yellow→red gradient)
    - Render relationship edges with type labels
    - Support pan, zoom, click-to-select interactions
    - Render within 3 seconds for up to 500 visible nodes
    - Implement pagination/progressive loading for graphs > 500 nodes (ranked by threat score)
    - _Requirements: 11.1, 11.9_

  - [ ] 20.3 Implement alert feed component
    - Create `frontend/src/components/AlertFeed.tsx`
    - Display up to 200 active alerts sorted by severity then timestamp (descending)
    - Show new alerts within 5 seconds of generation via WebSocket
    - Implement acknowledge/dismiss actions with notes input (≤5000 chars)
    - Propagate acknowledgment to all connected sessions within 5 seconds
    - _Requirements: 11.2, 11.8_

  - [ ] 20.4 Implement entity profile panel
    - Create `frontend/src/components/EntityProfile.tsx`
    - Display entity type, attributes (up to 50), source provenance, threat score with factor breakdown
    - Show up to 20 related entities ranked by relationship strength
    - Show 90-day activity timeline
    - Load within 2 seconds of entity selection
    - _Requirements: 11.3_

- [ ] 21. Dashboard Frontend - Search, Filters, and Real-time
  - [ ] 21.1 Implement search and filter functionality
    - Create `frontend/src/components/SearchBar.tsx` with full-text and faceted search
    - Create `frontend/src/components/FilterPanel.tsx` with controls: entity type, relationship type, score range, time range, data source
    - Return up to 100 results within 2 seconds; apply filters within 2 seconds
    - Display "no results found" message with applied criteria when query returns empty
    - _Requirements: 11.4, 11.5, 11.10_

  - [ ] 21.2 Implement WebSocket client and connection status
    - Create `frontend/src/hooks/useWebSocket.ts` with connection management
    - Implement automatic reconnection: 5-second intervals, up to 6 attempts
    - Create `frontend/src/components/ConnectionStatus.tsx` indicator showing connection health
    - Show stale-data warning on disconnection; provide manual reconnect option after 6 failed attempts
    - Push real-time updates to graph, alerts, and entity views without page refresh
    - _Requirements: 11.6, 11.7_

- [ ] 22. Checkpoint - Full system integration verification
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 23. Integration wiring and end-to-end pipeline
  - [ ] 23.1 Wire complete data pipeline end-to-end
    - Ensure ingestion triggers extraction, extraction triggers resolution, resolution triggers graph update, graph update triggers scoring, scoring triggers alerts
    - Verify all Celery task chains execute correctly
    - Verify WebSocket notifications fire for all entity/alert/graph changes
    - Verify dashboard receives real-time updates from all pipeline stages
    - _Requirements: 5.6, 7.6, 8.5, 10.3, 11.6_

  - [ ] 23.2 Implement graph export functionality
    - Create `backend/app/services/graph/graph_exporter.py`
    - Implement JSON-LD export for knowledge graph subgraphs (up to 100,000 nodes)
    - Implement GraphML export as alternative format
    - Wire to GET `/api/v1/graph/export` endpoint
    - _Requirements: 13.3_

  - [ ]* 23.3 Write integration tests for end-to-end pipeline
    - Test full flow: news ingestion → entity extraction → resolution → graph → scoring → alert → WebSocket
    - Test full flow: maritime data → signal loss → dark vessel → alert
    - Test full flow: flight data → bounding box crossing → alert
    - Test LLM reasoning chain with mocked OpenAI responses
    - _Requirements: 1.1–1.7, 5.1–5.8, 6.1–6.8, 7.1–7.8, 8.1–8.8, 10.1–10.7_

- [ ] 24. Final checkpoint - Complete system verification
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation at infrastructure, ingestion, processing, intelligence, and integration stages
- Property tests validate universal correctness properties defined in the design document using the Hypothesis library
- Unit tests validate specific examples and edge cases
- Backend is Python (FastAPI + Celery), Frontend is TypeScript (Next.js 14)
- All Celery workers share Redis as the message broker
- PostgreSQL LISTEN/NOTIFY bridges database changes to WebSocket for real-time dashboard updates

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3"] },
    { "id": 1, "tasks": ["2.1", "2.2", "2.3", "2.4"] },
    { "id": 2, "tasks": ["3.1", "3.2", "5.1", "5.2"] },
    { "id": 3, "tasks": ["3.3", "3.4", "5.3", "5.4", "5.5"] },
    { "id": 4, "tasks": ["6.1", "6.2", "6.3", "7.1", "7.3"] },
    { "id": 5, "tasks": ["6.4", "6.5", "7.2", "7.4", "7.5"] },
    { "id": 6, "tasks": ["9.1", "9.2"] },
    { "id": 7, "tasks": ["9.3", "9.4"] },
    { "id": 8, "tasks": ["10.1"] },
    { "id": 9, "tasks": ["10.2", "10.3", "10.4", "10.5"] },
    { "id": 10, "tasks": ["11.1", "11.2"] },
    { "id": 11, "tasks": ["11.3", "11.4", "11.5"] },
    { "id": 12, "tasks": ["13.1"] },
    { "id": 13, "tasks": ["13.2", "13.3", "13.4", "13.5", "13.6"] },
    { "id": 14, "tasks": ["14.1"] },
    { "id": 15, "tasks": ["14.2", "14.3", "14.4"] },
    { "id": 16, "tasks": ["15.1"] },
    { "id": 17, "tasks": ["15.2", "15.3", "15.4", "15.5"] },
    { "id": 18, "tasks": ["17.1", "17.2", "17.3", "17.4"] },
    { "id": 19, "tasks": ["18.1", "18.2", "19.1", "19.2", "19.3"] },
    { "id": 20, "tasks": ["20.1", "20.2", "20.3", "20.4"] },
    { "id": 21, "tasks": ["21.1", "21.2"] },
    { "id": 22, "tasks": ["23.1", "23.2", "23.3"] }
  ]
}
```
