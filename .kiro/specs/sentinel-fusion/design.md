# Design Document: SentinelFusion AI-Powered OSINT Fusion Engine

## Overview

SentinelFusion is a multi-source Open Source Intelligence (OSINT) fusion engine that automates the collection, correlation, and analysis of intelligence data from news feeds, social media, aviation (ADS-B), and maritime (AIS) tracking sources. The system leverages AI/ML capabilities (SpaCy NER, Sentence Transformers, LangGraph + OpenAI) to extract entities, resolve them into canonical records, build a knowledge graph in Neo4j, compute threat scores, and generate actionable alerts for intelligence analysts.

### Key Design Decisions

1. **Event-Driven Architecture**: The system uses an event-driven pipeline where data flows from ingestion through processing stages asynchronously, enabling scalability and loose coupling between subsystems.
2. **Dual-Database Strategy**: PostgreSQL serves as the system of record for structured data, audit trails, and transactional state, while Neo4j provides the relationship-rich knowledge graph for analytical queries.
3. **Real-Time Push via PostgreSQL LISTEN/NOTIFY + WebSocket**: The dashboard receives updates in real time by leveraging PostgreSQL's native LISTEN/NOTIFY mechanism to push changes through FastAPI WebSocket connections to the Next.js frontend.
4. **LangGraph State Machine for LLM Reasoning**: Multi-step analytical reasoning is orchestrated using LangGraph's directed graph model, enabling conditional routing, retry logic, and stateful multi-step inference.
5. **Embedding-Based Entity Resolution**: Sentence Transformers generate dense vector embeddings for entity mentions, enabling fuzzy matching via cosine similarity to resolve mentions across disparate sources into canonical entities.

---

## Architecture

### High-Level System Architecture

```mermaid
graph TB
    subgraph Data Sources
        RSS[RSS/Atom Feeds]
        SM[Social Media APIs]
        ADSB[ADS-B Flight Data]
        AIS[AIS Maritime Data]
    end

    subgraph Ingestion Layer
        IE[Ingestion Engine<br/>FastAPI Workers]
        Q[Task Queue<br/>Celery + Redis]
    end

    subgraph Processing Layer
        EE[Entity Extractor<br/>SpaCy NER]
        ER[Entity Resolver<br/>Sentence Transformers]
        KGB[Knowledge Graph Builder]
        TS[Threat Scorer]
    end

    subgraph Intelligence Layer
        LR[LLM Reasoner<br/>LangGraph + OpenAI]
        AG[Alert Generator]
    end

    subgraph Storage Layer
        PG[(PostgreSQL)]
        N4J[(Neo4j)]
        Redis[(Redis Cache)]
    end

    subgraph Presentation Layer
        API[FastAPI REST API]
        WS[WebSocket Server]
        FE[Next.js Dashboard]
    end

    RSS --> IE
    SM --> IE
    ADSB --> IE
    AIS --> IE
    IE --> Q
    Q --> EE
    EE --> ER
    ER --> KGB
    KGB --> N4J
    KGB --> TS
    TS --> AG
    TS --> LR
    AG --> WS
    LR --> AG
    IE --> PG
    EE --> PG
    ER --> PG
    TS --> PG
    AG --> PG
    API --> PG
    API --> N4J
    WS --> FE
    API --> FE
```

### Deployment Architecture

```mermaid
graph LR
    subgraph Container Orchestration
        subgraph API Tier
            FA1[FastAPI App 1]
            FA2[FastAPI App 2]
        end
        subgraph Workers
            CW1[Celery Worker - Ingestion]
            CW2[Celery Worker - NLP]
            CW3[Celery Worker - Graph]
            CW4[Celery Worker - Scoring]
        end
        subgraph Frontend
            NJ[Next.js App]
        end
    end

    subgraph Data Tier
        PG[(PostgreSQL<br/>Primary + Replica)]
        N4J[(Neo4j Cluster)]
        RD[(Redis<br/>Queue + Cache)]
    end

    LB[Load Balancer] --> FA1
    LB --> FA2
    LB --> NJ
    FA1 --> PG
    FA2 --> PG
    FA1 --> N4J
    CW1 --> PG
    CW2 --> PG
    CW3 --> N4J
    CW4 --> PG
    CW1 --> RD
    CW2 --> RD
    CW3 --> RD
    CW4 --> RD
```

### Data Flow Pipeline

```mermaid
sequenceDiagram
    participant DS as Data Source
    participant IE as Ingestion Engine
    participant PG as PostgreSQL
    participant EE as Entity Extractor
    participant ER as Entity Resolver
    participant KGB as KG Builder
    participant N4J as Neo4j
    participant TS as Threat Scorer
    participant AG as Alert Generator
    participant WS as WebSocket
    participant FE as Dashboard

    DS->>IE: Raw data (RSS/API/ADS-B/AIS)
    IE->>PG: Store normalized record
    IE->>EE: Dispatch extraction task
    EE->>PG: Store entity mentions
    EE->>ER: Dispatch resolution task
    ER->>PG: Create/update Canonical Entity
    ER->>KGB: Dispatch graph update
    KGB->>N4J: Create/update nodes + edges
    KGB->>TS: Dispatch scoring task
    TS->>PG: Store threat score
    TS->>AG: Notify if threshold exceeded
    AG->>PG: Store alert
    AG->>WS: Push alert notification
    WS->>FE: Real-time update
```

---

## Components and Interfaces

### 1. Ingestion Engine

**Responsibility**: Collect, validate, normalize, and persist raw intelligence data from external sources.

**Technology**: FastAPI background tasks + Celery workers

**Sub-components**:

| Component | Description |
|-----------|-------------|
| `FeedCollector` | Polls RSS/Atom feeds at configurable intervals (1–60 min) |
| `SocialMediaCollector` | Monitors social media APIs with rate limit handling |
| `FlightTracker` | Collects ADS-B position data at ≤30s intervals |
| `MaritimeTracker` | Collects AIS position data at ≤60s intervals |
| `DataNormalizer` | Transforms raw data into internal schema |
| `DuplicateDetector` | Content-hash and URL-based deduplication |
| `RetryManager` | Exponential backoff with configurable max retries |

**Interfaces**:

```python
class IngestionPipeline(Protocol):
    async def collect(self) -> list[RawRecord]: ...
    async def normalize(self, raw: RawRecord) -> NormalizedRecord: ...
    async def validate(self, record: NormalizedRecord) -> ValidationResult: ...
    async def store(self, record: NormalizedRecord) -> str: ...  # returns record_id

class FeedConfig(BaseModel):
    feed_url: str
    poll_interval_seconds: int = 300  # 1-3600
    source_reliability: int = 3  # 1-5
    enabled: bool = True

class FlightTrackingConfig(BaseModel):
    aircraft_ids: list[str]  # ICAO24 identifiers, max 500
    bounding_boxes: list[BoundingBox]  # max 20
    poll_interval_seconds: int = 30

class MaritimeTrackingConfig(BaseModel):
    vessel_mmsis: list[str]  # max 10,000
    bounding_boxes: list[BoundingBox]  # max 100
    poll_interval_seconds: int = 60
```

### 2. Entity Extractor

**Responsibility**: Process ingested text to identify and classify named entities using SpaCy NER with custom entity types.

**Technology**: SpaCy v3 with custom-trained NER model + transformer pipeline

**Design Rationale**: SpaCy is used for its high-throughput NER capabilities. A custom model is trained on intelligence domain data to recognize domain-specific entity types (Vessel, Aircraft) beyond standard NER categories (Person, Organization, Location). The pipeline uses SpaCy's component architecture to chain tokenization, NER, and co-occurrence extraction.

**Interfaces**:

```python
class EntityExtractor(Protocol):
    async def extract(self, text: str, source_record_id: str) -> ExtractionResult: ...

class ExtractionResult(BaseModel):
    entities: list[ExtractedEntity]
    co_occurrences: list[CoOccurrence]
    processing_time_ms: int

class ExtractedEntity(BaseModel):
    text: str
    entity_type: EntityType  # Person, Organization, Location, Vessel, Aircraft, Event
    confidence: float  # 0.0 to 1.0
    span_start: int
    span_end: int
    source_record_id: str
    low_confidence: bool  # True if confidence < 0.5

class CoOccurrence(BaseModel):
    entity_a_id: str
    entity_b_id: str
    context_window: str  # up to 5 sentences
    source_record_id: str
```

### 3. Entity Resolver

**Responsibility**: Resolve entity mentions across sources into canonical records using embedding-based similarity.

**Technology**: Sentence Transformers (all-MiniLM-L6-v2 or domain-tuned model) + pgvector for embedding storage

**Design Rationale**: Sentence Transformers generate dense 384-dimensional embeddings for entity mentions. Cosine similarity with a configurable threshold (default 0.85) determines match candidates. The system uses a tiered resolution strategy: exact match → embedding similarity → analyst review for ambiguous cases. pgvector extension in PostgreSQL enables efficient nearest-neighbor search on embeddings without a separate vector database.

**Interfaces**:

```python
class EntityResolver(Protocol):
    async def resolve(self, mention: ExtractedEntity) -> ResolutionResult: ...
    async def merge_entities(self, entity_ids: list[str], analyst_id: str) -> str: ...

class ResolutionResult(BaseModel):
    action: ResolutionAction  # MERGED, CREATED, FLAGGED_FOR_REVIEW
    canonical_entity_id: str | None
    candidates: list[ResolutionCandidate]
    embedding_vector: list[float]

class ResolutionCandidate(BaseModel):
    canonical_entity_id: str
    similarity_score: float  # cosine similarity
    entity_name: str

class CanonicalEntity(BaseModel):
    entity_id: str
    entity_type: EntityType
    primary_name: str
    aliases: list[str]
    attributes: dict[str, Any]
    embedding_vector: list[float]
    provenance: list[ProvenanceRecord]
    created_at: datetime
    updated_at: datetime
```

### 4. Knowledge Graph Builder

**Responsibility**: Construct and maintain the Neo4j knowledge graph representing entities and their relationships.

**Technology**: Neo4j Python driver (neo4j-driver) with async support

**Design Rationale**: Neo4j is chosen for its native graph storage and Cypher query language which naturally expresses relationship traversal patterns needed for intelligence analysis. The builder uses a write-ahead approach where operations are queued in PostgreSQL before being applied to Neo4j, ensuring durability even if Neo4j is temporarily unavailable.

**Interfaces**:

```python
class KnowledgeGraphBuilder(Protocol):
    async def upsert_entity_node(self, entity: CanonicalEntity) -> None: ...
    async def create_relationship(self, rel: RelationshipEdge) -> None: ...
    async def reinforce_relationship(self, rel_id: str, source_ref: str) -> None: ...
    async def mark_stale(self, staleness_threshold_days: int = 90) -> int: ...

class RelationshipEdge(BaseModel):
    source_entity_id: str
    target_entity_id: str
    relationship_type: RelationshipType  # associated_with, travels_with, located_at, etc.
    confidence: float  # 0.0 to 1.0
    weight: int = 1  # incremented on reinforcement, max 10,000
    source_references: list[str]  # max 500
    created_at: datetime
    last_updated: datetime
    stale: bool = False

class RelationshipType(str, Enum):
    ASSOCIATED_WITH = "associated_with"
    TRAVELS_WITH = "travels_with"
    LOCATED_AT = "located_at"
    OWNED_BY = "owned_by"
    EMPLOYED_BY = "employed_by"
    COMMUNICATES_WITH = "communicates_with"
    RELATED_TO = "related_to"
```

### 5. Threat Scorer

**Responsibility**: Compute and maintain threat scores for canonical entities based on weighted behavioral indicators.

**Technology**: Python scoring engine with configurable weight profiles

**Design Rationale**: The scoring engine uses a weighted linear combination of indicator categories. Weights are analyst-configurable and must sum to 100%. Temporal decay ensures recent evidence has greater influence. The scorer maintains an explanation chain for each score computation, supporting the explainability requirement.

**Interfaces**:

```python
class ThreatScorer(Protocol):
    async def compute_score(self, entity_id: str) -> ThreatScoreResult: ...
    async def explain_score(self, entity_id: str) -> ScoreExplanation: ...
    async def recalculate_connected(self, entity_id: str) -> list[str]: ...

class ThreatScoreResult(BaseModel):
    entity_id: str
    score: int  # 0-100
    previous_score: int | None
    scoring_status: ScoringStatus  # SCORED, INSUFFICIENT_DATA
    contributing_factors: list[ScoringFactor]
    computed_at: datetime

class ScoringFactor(BaseModel):
    category: IndicatorCategory
    raw_value: float
    weight: float  # percentage, all weights sum to 100%
    contribution: float  # weighted value
    description: str

class IndicatorCategory(str, Enum):
    BEHAVIORAL_PATTERNS = "behavioral_patterns"
    RELATIONSHIP_NETWORK = "relationship_network"
    HISTORICAL_ACTIVITY = "historical_activity"
    SOURCE_RELIABILITY = "source_reliability"
    TEMPORAL_RECENCY = "temporal_recency"

class ScoringWeightConfig(BaseModel):
    behavioral_patterns_weight: float = 25.0
    relationship_network_weight: float = 25.0
    historical_activity_weight: float = 20.0
    source_reliability_weight: float = 15.0
    temporal_recency_weight: float = 15.0
```

### 6. LLM Reasoner

**Responsibility**: Execute multi-step analytical reasoning to generate intelligence reports, hypotheses, and threat context summaries.

**Technology**: LangGraph for workflow orchestration + OpenAI API (GPT-4) for inference

**Design Rationale**: LangGraph models the reasoning process as a directed graph with conditional branching. Each node in the graph represents a reasoning step (gather context → identify patterns → generate hypotheses → evaluate evidence → synthesize report). The graph supports cycles for iterative refinement and conditional routing based on confidence levels. This approach enables transparent, auditable reasoning chains with explicit state at each step.

**Reasoning Graph Structure**:

```mermaid
stateDiagram-v2
    [*] --> GatherContext
    GatherContext --> IdentifyPatterns
    IdentifyPatterns --> GenerateHypotheses
    GenerateHypotheses --> EvaluateEvidence
    EvaluateEvidence --> RefinementNeeded: Low confidence
    RefinementNeeded --> GatherContext
    EvaluateEvidence --> SynthesizeReport: Sufficient confidence
    SynthesizeReport --> [*]
```

**Interfaces**:

```python
class LLMReasoner(Protocol):
    async def generate_report(
        self, entity_ids: list[str], request_type: ReportType
    ) -> IntelligenceReport: ...
    async def generate_threat_context(
        self, entity_id: str, score_change_event: ScoreChangeEvent
    ) -> ThreatContextSummary: ...

class IntelligenceReport(BaseModel):
    report_id: str
    entity_ids: list[str]
    situation_summary: str
    patterns: list[IdentifiedPattern]
    hypotheses: list[Hypothesis]  # 1-10
    evidence_chains: list[EvidenceChain]
    recommended_steps: list[str]  # 1-5
    generated_at: datetime
    generation_time_seconds: float

class Hypothesis(BaseModel):
    hypothesis_id: str
    statement: str
    confidence: ConfidenceLevel  # LOW, MEDIUM, HIGH
    supporting_sources: list[SourceCitation]
    source_categories: set[str]

class ConfidenceLevel(str, Enum):
    LOW = "low"      # 1 source or single category
    MEDIUM = "medium"  # 2-3 sources from 2+ categories
    HIGH = "high"    # 4+ sources from 3+ categories

class ThreatContextSummary(BaseModel):
    entity_id: str
    summary: str  # max 500 words
    score_change: ScoreChangeEvent
    relevant_activity_72h: list[ActivityRecord]
    generated_at: datetime
```

### 7. Alert Generator

**Responsibility**: Evaluate conditions against configurable rules and generate prioritized alerts.

**Technology**: Rule engine implemented as Python class hierarchy + Celery Beat for scheduled evaluations

**Interfaces**:

```python
class AlertGenerator(Protocol):
    async def evaluate_rules(self, event: IntelligenceEvent) -> list[Alert]: ...
    async def create_alert(self, alert: Alert) -> str: ...
    async def acknowledge_alert(self, alert_id: str, analyst_id: str, notes: str) -> None: ...
    async def escalate_alert(self, alert_id: str) -> None: ...

class Alert(BaseModel):
    alert_id: str
    severity: AlertSeverity  # CRITICAL, HIGH, MEDIUM, LOW
    title: str  # max 200 chars
    summary: str  # max 2000 chars
    trigger_type: AlertTriggerType
    entity_references: list[str]
    source_event_id: str | None
    created_at: datetime
    acknowledged_at: datetime | None
    acknowledged_by: str | None
    escalated: bool = False
    notes: str | None  # max 5000 chars

class AlertSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class AlertTriggerType(str, Enum):
    THREAT_SCORE_THRESHOLD = "threat_score_threshold"
    NEW_RELATIONSHIP = "new_relationship"
    GEO_BOUNDARY_CROSSING = "geo_boundary_crossing"
    SIGNAL_LOSS = "signal_loss"
    DARK_VESSEL = "dark_vessel"
    LLM_CRITICAL_FINDING = "llm_critical_finding"

class AlertRule(BaseModel):
    rule_id: str
    rule_type: AlertTriggerType
    conditions: dict[str, Any]
    severity: AlertSeverity
    enabled: bool = True
    escalation_period_minutes: int = 30
```

### 8. Dashboard (Next.js Frontend)

**Responsibility**: Provide real-time visualization and analyst interaction interface.

**Technology**: Next.js 14 (App Router) + D3.js/Cytoscape.js for graph visualization + WebSocket client

**Key UI Components**:

| Component | Description |
|-----------|-------------|
| `KnowledgeGraphView` | Interactive graph visualization with pan/zoom/select (Cytoscape.js) |
| `AlertFeed` | Real-time scrolling alert list sorted by severity/time |
| `EntityProfile` | Detail panel showing entity attributes, provenance, threat score |
| `SearchBar` | Full-text and faceted search across entities |
| `FilterPanel` | Controls for entity type, score range, time range, source |
| `ConnectionStatus` | WebSocket health indicator with reconnection logic |

**WebSocket Integration**:

The frontend establishes a WebSocket connection to the FastAPI backend on page load. The backend uses PostgreSQL LISTEN/NOTIFY to detect data changes and pushes events through the WebSocket. If the connection drops, the client attempts reconnection at 5-second intervals (up to 6 attempts) before showing a manual reconnect option.

---

## Data Models

### PostgreSQL Schema

```sql
-- Core data records
CREATE TABLE ingested_records (
    record_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_type VARCHAR(50) NOT NULL,  -- 'news', 'social_media', 'flight', 'maritime'
    source_identifier VARCHAR(500) NOT NULL,
    title VARCHAR(500),
    body_text TEXT,
    raw_content JSONB,
    publication_date TIMESTAMPTZ,
    author VARCHAR(200),
    source_url VARCHAR(2000),
    source_reliability INT CHECK (source_reliability BETWEEN 1 AND 5),
    content_hash VARCHAR(64) UNIQUE,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processing_status VARCHAR(20) DEFAULT 'pending'
);

-- Social media specific
CREATE TABLE social_media_posts (
    post_id UUID PRIMARY KEY REFERENCES ingested_records(record_id),
    platform VARCHAR(50) NOT NULL,
    platform_post_id VARCHAR(200) NOT NULL,
    author_handle VARCHAR(200),
    likes INT DEFAULT 0,
    shares INT DEFAULT 0,
    replies INT DEFAULT 0,
    views INT DEFAULT 0,
    media_urls TEXT[],
    last_engagement_update TIMESTAMPTZ,
    UNIQUE (platform, platform_post_id)
);

-- Flight tracking
CREATE TABLE flight_positions (
    position_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    record_id UUID REFERENCES ingested_records(record_id),
    callsign VARCHAR(8),
    icao24 VARCHAR(6) NOT NULL,
    latitude DOUBLE PRECISION NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude DOUBLE PRECISION NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    altitude_feet INT CHECK (altitude_feet BETWEEN 0 AND 60000),
    heading DOUBLE PRECISION CHECK (heading BETWEEN 0 AND 360),
    velocity_knots DOUBLE PRECISION CHECK (velocity_knots BETWEEN 0 AND 2000),
    signal_lost BOOLEAN DEFAULT FALSE,
    recorded_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE flight_routes (
    route_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    icao24 VARCHAR(6) NOT NULL,
    departure_lat DOUBLE PRECISION,
    departure_lon DOUBLE PRECISION,
    destination_lat DOUBLE PRECISION,
    destination_lon DOUBLE PRECISION,
    waypoints JSONB,  -- array of {lat, lon, alt, timestamp}
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Maritime tracking
CREATE TABLE vessel_positions (
    position_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    record_id UUID REFERENCES ingested_records(record_id),
    mmsi VARCHAR(9) NOT NULL,
    imo_number VARCHAR(10),
    vessel_name VARCHAR(200),
    latitude DOUBLE PRECISION NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude DOUBLE PRECISION NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    speed_over_ground DOUBLE PRECISION CHECK (speed_over_ground BETWEEN 0 AND 102.2),
    course_over_ground DOUBLE PRECISION CHECK (course_over_ground BETWEEN 0 AND 359.9),
    heading INT CHECK (heading BETWEEN 0 AND 359),
    vessel_status VARCHAR(20) DEFAULT 'active',  -- active, signal_lost, dark_vessel
    recorded_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE vessel_voyages (
    voyage_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    mmsi VARCHAR(9) NOT NULL,
    departure_port VARCHAR(200),
    destination_port VARCHAR(200),
    eta TIMESTAMPTZ,
    position_count INT NOT NULL,
    track_duration_minutes INT NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Entity extraction & resolution
CREATE TABLE entity_mentions (
    mention_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_record_id UUID NOT NULL REFERENCES ingested_records(record_id),
    entity_text VARCHAR(500) NOT NULL,
    entity_type VARCHAR(50) NOT NULL,
    confidence FLOAT NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    span_start INT NOT NULL,
    span_end INT NOT NULL,
    low_confidence BOOLEAN DEFAULT FALSE,
    canonical_entity_id UUID REFERENCES canonical_entities(entity_id),
    embedding_vector vector(384),  -- pgvector
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE canonical_entities (
    entity_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_type VARCHAR(50) NOT NULL,
    primary_name VARCHAR(500) NOT NULL,
    aliases TEXT[] DEFAULT '{}',
    attributes JSONB DEFAULT '{}',
    embedding_vector vector(384),
    source_count INT DEFAULT 1,
    scoring_status VARCHAR(20) DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE entity_provenance (
    provenance_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    canonical_entity_id UUID NOT NULL REFERENCES canonical_entities(entity_id),
    mention_id UUID NOT NULL REFERENCES entity_mentions(mention_id),
    source_record_id UUID NOT NULL REFERENCES ingested_records(record_id),
    source_type VARCHAR(50) NOT NULL,
    contributed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Threat scoring
CREATE TABLE threat_scores (
    score_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_id UUID NOT NULL REFERENCES canonical_entities(entity_id),
    score INT NOT NULL CHECK (score BETWEEN 0 AND 100),
    scoring_status VARCHAR(20) NOT NULL,  -- 'scored', 'insufficient_data'
    contributing_factors JSONB NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE threat_score_history (
    history_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_id UUID NOT NULL REFERENCES canonical_entities(entity_id),
    previous_score INT NOT NULL,
    new_score INT NOT NULL,
    change_magnitude INT NOT NULL,
    top_factors JSONB NOT NULL,  -- top 5 contributing factors
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Alerts
CREATE TABLE alerts (
    alert_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    severity VARCHAR(10) NOT NULL CHECK (severity IN ('critical', 'high', 'medium', 'low')),
    title VARCHAR(200) NOT NULL,
    summary VARCHAR(2000) NOT NULL,
    trigger_type VARCHAR(50) NOT NULL,
    source_event_id VARCHAR(200),
    entity_references UUID[] DEFAULT '{}',
    composite_alert_id UUID REFERENCES alerts(alert_id),
    acknowledged_at TIMESTAMPTZ,
    acknowledged_by UUID,
    escalated BOOLEAN DEFAULT FALSE,
    notes VARCHAR(5000),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE alert_audit_trail (
    audit_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    alert_id UUID NOT NULL REFERENCES alerts(alert_id),
    action VARCHAR(50) NOT NULL,
    analyst_id UUID NOT NULL,
    notes VARCHAR(5000),
    performed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Intelligence reports
CREATE TABLE intelligence_reports (
    report_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_ids UUID[] NOT NULL,
    report_type VARCHAR(30) NOT NULL,
    situation_summary TEXT NOT NULL,
    patterns JSONB NOT NULL,
    hypotheses JSONB NOT NULL,
    evidence_chains JSONB NOT NULL,
    recommended_steps JSONB NOT NULL,
    generation_time_seconds FLOAT NOT NULL,
    generated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Auth & access control
CREATE TABLE users (
    user_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    username VARCHAR(100) UNIQUE NOT NULL,
    password_hash VARCHAR(200) NOT NULL,
    role VARCHAR(20) NOT NULL CHECK (role IN ('admin', 'analyst', 'viewer')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login TIMESTAMPTZ
);

CREATE TABLE audit_log (
    log_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(user_id),
    action_type VARCHAR(100) NOT NULL,
    affected_resources JSONB NOT NULL,
    ip_address INET,
    performed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Pipeline management
CREATE TABLE ingestion_pipelines (
    pipeline_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pipeline_type VARCHAR(50) NOT NULL,
    config JSONB NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'active',  -- active, degraded, disabled, error
    last_success_at TIMESTAMPTZ,
    consecutive_failures INT DEFAULT 0,
    error_count_24h INT DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes
CREATE INDEX idx_ingested_records_source_type ON ingested_records(source_type);
CREATE INDEX idx_ingested_records_ingested_at ON ingested_records(ingested_at);
CREATE INDEX idx_entity_mentions_canonical ON entity_mentions(canonical_entity_id);
CREATE INDEX idx_entity_mentions_source ON entity_mentions(source_record_id);
CREATE INDEX idx_canonical_entities_type ON canonical_entities(entity_type);
CREATE INDEX idx_threat_scores_entity ON threat_scores(entity_id);
CREATE INDEX idx_threat_scores_computed ON threat_scores(computed_at);
CREATE INDEX idx_alerts_severity ON alerts(severity);
CREATE INDEX idx_alerts_created ON alerts(created_at);
CREATE INDEX idx_alerts_acknowledged ON alerts(acknowledged_at) WHERE acknowledged_at IS NULL;
CREATE INDEX idx_flight_positions_icao ON flight_positions(icao24, recorded_at);
CREATE INDEX idx_vessel_positions_mmsi ON vessel_positions(mmsi, recorded_at);
CREATE INDEX idx_entity_mentions_embedding ON entity_mentions USING ivfflat (embedding_vector vector_cosine_ops);
CREATE INDEX idx_canonical_entities_embedding ON canonical_entities USING ivfflat (embedding_vector vector_cosine_ops);
```

### Neo4j Graph Schema

```
// Entity Nodes
(:Entity {
    entity_id: String,       // matches PostgreSQL canonical_entities.entity_id
    entity_type: String,     // Person, Organization, Location, Vessel, Aircraft, Event
    primary_name: String,
    aliases: [String],
    threat_score: Integer,   // 0-100
    source_count: Integer,
    created_at: DateTime,
    last_updated: DateTime,
    stale: Boolean
})

// Relationship Edges
[:ASSOCIATED_WITH {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]
[:TRAVELS_WITH {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]
[:LOCATED_AT {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]
[:OWNED_BY {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]
[:EMPLOYED_BY {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]
[:COMMUNICATES_WITH {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]
[:RELATED_TO {weight: Integer, confidence: Float, source_refs: [String], created_at: DateTime, last_updated: DateTime, stale: Boolean}]

// Indexes
CREATE INDEX entity_id_idx FOR (e:Entity) ON (e.entity_id)
CREATE INDEX entity_type_idx FOR (e:Entity) ON (e.entity_type)
CREATE INDEX entity_threat_idx FOR (e:Entity) ON (e.threat_score)
```

### API Design (FastAPI Endpoints)

#### Ingestion Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/pipelines` | List all ingestion pipelines with status |
| POST | `/api/v1/pipelines` | Create and validate new pipeline |
| GET | `/api/v1/pipelines/{id}` | Get pipeline details |
| PUT | `/api/v1/pipelines/{id}` | Update pipeline configuration |
| DELETE | `/api/v1/pipelines/{id}` | Disable/remove pipeline |
| GET | `/api/v1/pipelines/health` | Health check for all pipelines |
| GET | `/api/v1/pipelines/metrics` | Throughput, latency, error rates |

#### Entity Operations

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/entities` | Search/list entities with filters |
| GET | `/api/v1/entities/{id}` | Get entity profile with provenance |
| GET | `/api/v1/entities/{id}/relationships` | Get entity relationships |
| GET | `/api/v1/entities/{id}/timeline` | Get entity activity timeline |
| GET | `/api/v1/entities/{id}/threat-score` | Get score with explanation |
| POST | `/api/v1/entities/merge` | Analyst-confirmed entity merge |
| GET | `/api/v1/entities/review-queue` | Entities flagged for analyst review |

#### Knowledge Graph

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/graph/subgraph` | Get subgraph around entity/entities |
| GET | `/api/v1/graph/search` | Graph pattern search |
| GET | `/api/v1/graph/export` | Export graph to JSON-LD/GraphML |
| GET | `/api/v1/graph/stats` | Graph statistics (node/edge counts) |

#### Threat Scoring

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/threats/scores` | List entities by threat score range |
| GET | `/api/v1/threats/{entity_id}/explain` | Explain score breakdown |
| PUT | `/api/v1/threats/config` | Update scoring weight configuration |
| GET | `/api/v1/threats/history/{entity_id}` | Score change history |

#### LLM Reasoning

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/intelligence/report` | Request intelligence report |
| GET | `/api/v1/intelligence/report/{id}` | Get generated report |
| GET | `/api/v1/intelligence/context/{entity_id}` | Get threat context summary |

#### Alerts

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/alerts` | List alerts with filters |
| GET | `/api/v1/alerts/{id}` | Get alert details |
| POST | `/api/v1/alerts/{id}/acknowledge` | Acknowledge alert |
| POST | `/api/v1/alerts/{id}/dismiss` | Dismiss alert |
| GET | `/api/v1/alerts/rules` | List alert rules |
| POST | `/api/v1/alerts/rules` | Create alert rule |
| PUT | `/api/v1/alerts/rules/{id}` | Update alert rule |

#### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/auth/login` | Authenticate, returns JWT |
| POST | `/api/v1/auth/refresh` | Refresh JWT token |
| POST | `/api/v1/auth/logout` | Revoke token |
| GET | `/api/v1/auth/me` | Get current user profile |

#### WebSocket

| Endpoint | Description |
|----------|-------------|
| `ws://host/ws/alerts` | Real-time alert stream |
| `ws://host/ws/entities` | Entity update stream |
| `ws://host/ws/graph` | Graph change stream |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Data Ingestion Round-Trip Fidelity

*For any* valid internal data model object, serializing it to JSON and then parsing the resulting JSON back into an internal data model SHALL produce an object with identical field names, values, and data types (disregarding key ordering and insignificant whitespace).

**Validates: Requirements 13.4**

### Property 2: Threat Score Bounded Range

*For any* canonical entity with data from 2 or more indicator categories, the computed threat score SHALL be an integer between 0 and 100 inclusive, and the sum of all indicator category weight contributions SHALL equal the total threat score.

**Validates: Requirements 8.1, 8.2**

### Property 3: Threat Score Insufficient Data Invariant

*For any* canonical entity with data from fewer than 2 indicator categories, the computed threat score SHALL be 0 and the scoring status SHALL be "insufficient data".

**Validates: Requirements 8.7**

### Property 4: Entity Resolution Embedding Consistency

*For any* entity mention, generating an embedding vector and computing cosine similarity against itself SHALL yield a similarity of 1.0 (within floating-point tolerance), and computing similarity against a semantically unrelated mention SHALL yield a score below the merge threshold.

**Validates: Requirements 6.1**

### Property 5: Entity Resolution Deterministic Merge

*For any* entity mention whose embedding has cosine similarity exceeding the configured threshold (default 0.85) with exactly one existing canonical entity, the resolver SHALL merge the mention into that canonical entity, and the canonical entity's provenance chain SHALL contain the new mention's source reference.

**Validates: Requirements 6.2, 6.6**

### Property 6: Duplicate Detection Idempotence

*For any* ingested news article, ingesting the same article (matching URL or content hash) multiple times SHALL result in exactly one stored record, and subsequent ingestion attempts SHALL be logged as duplicates without modifying the stored record.

**Validates: Requirements 1.5**

### Property 7: Knowledge Graph Relationship Reinforcement Monotonicity

*For any* existing relationship edge in the knowledge graph, when new evidence supports that relationship, the edge weight SHALL increase by exactly 1 (up to the maximum of 10,000) and the source reference list SHALL contain the new source reference.

**Validates: Requirements 7.3**

### Property 8: Alert Severity Escalation Ordering

*For any* alert that has been unacknowledged longer than the configured escalation period, the escalation SHALL increase severity by exactly one level (Low→Medium, Medium→High, High→Critical), and Critical-severity alerts SHALL remain at Critical after escalation.

**Validates: Requirements 10.5**

### Property 9: Hypothesis Confidence Level Classification

*For any* hypothesis generated by the LLM Reasoner, the confidence level SHALL be classified as Low (1 source or single category), Medium (2-3 sources from 2+ categories), or High (4+ sources from 3+ categories), and the classification SHALL be consistent with the counted supporting sources and categories.

**Validates: Requirements 9.3**

### Property 10: Flight Position Validation Invariant

*For any* flight position update, the system SHALL store it if and only if latitude is in [-90, 90], longitude is in [-180, 180], altitude is in [0, 60000] feet, heading is in [0, 360] degrees, and velocity is in [0, 2000] knots. Any update with values outside these ranges SHALL be discarded.

**Validates: Requirements 3.2, 3.3**

### Property 11: Maritime Signal Loss State Transitions

*For any* tracked vessel, the vessel status transitions SHALL follow the order: active → signal_lost (after >15 minutes silence) → dark_vessel (after ≥6 hours silence). The system SHALL never transition directly from active to dark_vessel without passing through signal_lost.

**Validates: Requirements 4.5, 4.6**

### Property 12: Alert Grouping Within Time Window

*For any* set of alerts triggered by entities sharing the same source event identifier within a 60-second window, the system SHALL group all such alerts into a single composite alert containing all contributing triggers.

**Validates: Requirements 10.4**

### Property 13: Graph Serialization Round-Trip

*For any* knowledge graph subgraph exported to JSON-LD or GraphML format, parsing the export back into graph structures SHALL produce an equivalent set of nodes and edges with identical attributes.

**Validates: Requirements 13.3**

### Property 14: Entity Extraction Confidence Gating

*For any* extracted entity with confidence below 0.5, the entity SHALL be stored with low_confidence=true and SHALL NOT be automatically inserted into the Knowledge Graph. Entities with confidence ≥ 0.5 SHALL be eligible for automatic Knowledge Graph insertion.

**Validates: Requirements 5.4**

### Property 15: Scoring Weight Configuration Invariant

*For any* valid threat scoring weight configuration, the sum of all indicator category weights SHALL equal exactly 100%, and the computed threat score SHALL equal the sum of (indicator_raw_value × indicator_weight / 100) rounded to the nearest integer.

**Validates: Requirements 8.1, 8.2**

---

## Error Handling

### Error Categories and Strategies

| Category | Strategy | Recovery |
|----------|----------|----------|
| **External API Unreachable** | Exponential backoff with configurable max retries | Queue pending work; emit alert after exhaustion |
| **Rate Limiting** | Queue requests; resume after reset window | Discard oldest if queue exceeds 10,000 |
| **Authentication Failure** | Retry token refresh 3x at 10s intervals | Alert on total failure; disable pipeline |
| **Data Validation Failure** | Reject individual record; continue processing | Log with reference to raw input |
| **Batch-Level Failure** | Halt batch after 1,000 consecutive parse failures | Emit error notification |
| **Neo4j Unavailable** | Retry 3x with exponential backoff | Persist to durable queue; replay on recovery |
| **OpenAI API Failure** | Retry 5x with 2s exponential backoff | Notify analyst if unresolved in 5 minutes |
| **WebSocket Disconnection** | Client reconnects at 5s intervals, 6 attempts | Show stale-data indicator; manual reconnect |
| **Embedding Generation Failure** | Retry 3x | Flag mention as unresolved |

### Circuit Breaker Pattern

For external dependencies (social media APIs, ADS-B sources, AIS sources, OpenAI API), the system implements a circuit breaker:

1. **Closed** (normal): Requests pass through
2. **Open** (failure threshold exceeded): Requests fail immediately; return cached/queued response
3. **Half-Open** (after cool-down): Single probe request; if successful, close circuit

### Structured Error Logging

All errors are logged with:
- Timestamp (UTC)
- Component identifier
- Error category
- Affected resource IDs
- Retry count
- Stack trace (for unexpected errors)
- Pipeline identifier (for ingestion errors)

---

## Testing Strategy

### Unit Tests

Unit tests cover individual component logic in isolation:

- **Ingestion**: Feed parsing, normalization, deduplication logic, validation rules
- **Entity Extraction**: NER output processing, confidence thresholding, co-occurrence detection
- **Entity Resolution**: Embedding generation, similarity computation, merge/create/flag decisions
- **Threat Scoring**: Weight calculation, decay functions, threshold detection, score composition
- **Alert Generation**: Rule evaluation, severity escalation, grouping logic, escalation timing
- **Data Parsing**: JSON/XML/CSV parsing, serialization round-trips, encoding handling

### Property-Based Tests

Property-based tests validate universal properties across randomized inputs:

- **Library**: [Hypothesis](https://hypothesis.readthedocs.io/) (Python PBT framework)
- **Configuration**: Minimum 100 iterations per property test
- **Tag format**: `Feature: sentinel-fusion, Property {N}: {property_text}`

Each correctness property defined above will be implemented as a property-based test:
- Property 1: Generate random data models, serialize/deserialize, verify round-trip equality
- Property 2: Generate random indicator values and weights, verify score in [0, 100] and weight sum = score
- Property 3: Generate entities with 0-1 indicator categories, verify score = 0
- Property 4: Generate random entity text, verify self-similarity = 1.0
- Property 5: Generate mentions with known similarity to one canonical entity, verify merge
- Property 6: Generate articles with same URL/hash, verify single storage
- Property 7: Generate evidence for existing relationships, verify weight increment
- Property 8: Generate alerts with various severities and elapsed times, verify escalation logic
- Property 9: Generate hypotheses with varying source counts, verify classification
- Property 10: Generate position data with valid/invalid coordinates, verify accept/reject
- Property 11: Generate vessel silence durations, verify state transition ordering
- Property 12: Generate alerts with shared source events in time windows, verify grouping
- Property 13: Generate graph subgraphs, export/re-import, verify equivalence
- Property 14: Generate entities with varying confidence, verify gating behavior
- Property 15: Generate weight configs summing to 100%, verify score computation

### Integration Tests

Integration tests verify cross-component interactions:

- End-to-end ingestion pipeline (source → storage → extraction → resolution)
- Knowledge graph construction from resolved entities
- Threat score recalculation cascade
- Alert generation from threat score changes
- WebSocket notification delivery
- LLM reasoning chain execution (with mocked OpenAI responses)
- Authentication and authorization flows

### Performance Tests

- Ingestion throughput: ≥1000 records/minute per pipeline
- Entity extraction: ≤30 seconds for records up to 50,000 characters
- Knowledge graph update: ≤60 seconds from canonical entity change
- Threat score recalculation: ≤120 seconds for connected entities
- Dashboard load: ≤3 seconds for 500-node graph
- Search response: ≤2 seconds for entity queries
- Intelligence report: ≤120 seconds for single entity, ≤300 seconds for cluster

