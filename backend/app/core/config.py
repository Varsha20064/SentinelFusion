"""Application configuration using Pydantic Settings.

Loads configuration from environment variables with sensible defaults
for local development. All sensitive values should be set via environment
variables in production deployments.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """SentinelFusion application settings.

    All settings can be overridden via environment variables.
    Environment variables are case-insensitive and use the prefix defined
    in model_config or match the field name directly.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "SentinelFusion"
    app_version: str = "0.1.0"
    debug: bool = False
    environment: str = "development"

    # API
    api_v1_prefix: str = "/api/v1"
    allowed_origins: list[str] = ["http://localhost:3000"]

    # PostgreSQL Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/sentinel_fusion"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Celery
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # JWT Authentication
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "neo4j"
    neo4j_database: str = "neo4j"

    # SpaCy
    spacy_model: str = "en_core_web_trf"

    # Sentence Transformers
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Entity Resolution
    entity_resolution_threshold: float = 0.85

    # Threat Scoring
    threat_score_critical_threshold: int = 80
    threat_score_lookback_days: int = 90

    # Knowledge Graph
    knowledge_graph_staleness_days: int = 90

    # Rate Limiting
    max_failed_auth_attempts: int = 5
    auth_block_duration_minutes: int = 15


settings = Settings()
