"""Initial schema for SentinelFusion

Revision ID: 001
Revises: None
Create Date: 2024-01-01 00:00:00.000000+00:00

Creates all 17 tables for the SentinelFusion OSINT Fusion Engine:
- ingested_records: Core data records from all sources
- social_media_posts: Social media specific metadata
- flight_positions: ADS-B aircraft position data
- flight_routes: Computed flight routes
- vessel_positions: AIS vessel position data
- vessel_voyages: Computed vessel voyages
- canonical_entities: Resolved entity records
- entity_mentions: Raw entity extractions (with pgvector embeddings)
- entity_provenance: Entity provenance tracking
- threat_scores: Entity threat score records
- threat_score_history: Score change history
- alerts: Generated alerts
- alert_audit_trail: Alert action audit trail
- intelligence_reports: LLM-generated intelligence reports
- users: Authentication and access control
- audit_log: System audit log
- ingestion_pipelines: Pipeline configuration and status

Also enables pgvector extension and creates all indexes including
IVFFlat indexes for embedding vector similarity search.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID, JSONB, ARRAY, INET

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Enable pgvector extension for embedding vector support
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # =========================================================================
    # Table 1: ingested_records - Core data records from all sources
    # =========================================================================
    op.create_table(
        "ingested_records",
        sa.Column("record_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("source_type", sa.String(50), nullable=False),
        sa.Column("source_identifier", sa.String(500), nullable=False),
        sa.Column("title", sa.String(500), nullable=True),
        sa.Column("body_text", sa.Text, nullable=True),
        sa.Column("raw_content", JSONB, nullable=True),
        sa.Column("publication_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("author", sa.String(200), nullable=True),
        sa.Column("source_url", sa.String(2000), nullable=True),
        sa.Column(
            "source_reliability",
            sa.Integer,
            sa.CheckConstraint("source_reliability BETWEEN 1 AND 5", name="ck_ingested_records_reliability"),
            nullable=True,
        ),
        sa.Column("content_hash", sa.String(64), unique=True, nullable=True),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
        sa.Column("processing_status", sa.String(20), server_default="pending", nullable=True),
    )

    # =========================================================================
    # Table 2: social_media_posts - Social media specific metadata
    # =========================================================================
    op.create_table(
        "social_media_posts",
        sa.Column(
            "post_id",
            UUID,
            sa.ForeignKey("ingested_records.record_id"),
            primary_key=True,
        ),
        sa.Column("platform", sa.String(50), nullable=False),
        sa.Column("platform_post_id", sa.String(200), nullable=False),
        sa.Column("author_handle", sa.String(200), nullable=True),
        sa.Column("likes", sa.Integer, server_default="0", nullable=True),
        sa.Column("shares", sa.Integer, server_default="0", nullable=True),
        sa.Column("replies", sa.Integer, server_default="0", nullable=True),
        sa.Column("views", sa.Integer, server_default="0", nullable=True),
        sa.Column("media_urls", ARRAY(sa.Text), nullable=True),
        sa.Column("last_engagement_update", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("platform", "platform_post_id", name="uq_social_media_platform_post"),
    )

    # =========================================================================
    # Table 3: flight_positions - ADS-B aircraft position data
    # =========================================================================
    op.create_table(
        "flight_positions",
        sa.Column("position_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("record_id", UUID, sa.ForeignKey("ingested_records.record_id"), nullable=True),
        sa.Column("callsign", sa.String(8), nullable=True),
        sa.Column("icao24", sa.String(6), nullable=False),
        sa.Column(
            "latitude",
            sa.Float(precision=53),
            sa.CheckConstraint("latitude BETWEEN -90 AND 90", name="ck_flight_positions_latitude"),
            nullable=False,
        ),
        sa.Column(
            "longitude",
            sa.Float(precision=53),
            sa.CheckConstraint("longitude BETWEEN -180 AND 180", name="ck_flight_positions_longitude"),
            nullable=False,
        ),
        sa.Column(
            "altitude_feet",
            sa.Integer,
            sa.CheckConstraint("altitude_feet BETWEEN 0 AND 60000", name="ck_flight_positions_altitude"),
            nullable=True,
        ),
        sa.Column(
            "heading",
            sa.Float(precision=53),
            sa.CheckConstraint("heading BETWEEN 0 AND 360", name="ck_flight_positions_heading"),
            nullable=True,
        ),
        sa.Column(
            "velocity_knots",
            sa.Float(precision=53),
            sa.CheckConstraint("velocity_knots BETWEEN 0 AND 2000", name="ck_flight_positions_velocity"),
            nullable=True,
        ),
        sa.Column("signal_lost", sa.Boolean, server_default="false", nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )

    # =========================================================================
    # Table 4: flight_routes - Computed flight routes
    # =========================================================================
    op.create_table(
        "flight_routes",
        sa.Column("route_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("icao24", sa.String(6), nullable=False),
        sa.Column("departure_lat", sa.Float(precision=53), nullable=True),
        sa.Column("departure_lon", sa.Float(precision=53), nullable=True),
        sa.Column("destination_lat", sa.Float(precision=53), nullable=True),
        sa.Column("destination_lon", sa.Float(precision=53), nullable=True),
        sa.Column("waypoints", JSONB, nullable=True),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 5: vessel_positions - AIS vessel position data
    # =========================================================================
    op.create_table(
        "vessel_positions",
        sa.Column("position_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("record_id", UUID, sa.ForeignKey("ingested_records.record_id"), nullable=True),
        sa.Column("mmsi", sa.String(9), nullable=False),
        sa.Column("imo_number", sa.String(10), nullable=True),
        sa.Column("vessel_name", sa.String(200), nullable=True),
        sa.Column(
            "latitude",
            sa.Float(precision=53),
            sa.CheckConstraint("latitude BETWEEN -90 AND 90", name="ck_vessel_positions_latitude"),
            nullable=False,
        ),
        sa.Column(
            "longitude",
            sa.Float(precision=53),
            sa.CheckConstraint("longitude BETWEEN -180 AND 180", name="ck_vessel_positions_longitude"),
            nullable=False,
        ),
        sa.Column(
            "speed_over_ground",
            sa.Float(precision=53),
            sa.CheckConstraint("speed_over_ground BETWEEN 0 AND 102.2", name="ck_vessel_positions_speed"),
            nullable=True,
        ),
        sa.Column(
            "course_over_ground",
            sa.Float(precision=53),
            sa.CheckConstraint("course_over_ground BETWEEN 0 AND 359.9", name="ck_vessel_positions_course"),
            nullable=True,
        ),
        sa.Column(
            "heading",
            sa.Integer,
            sa.CheckConstraint("heading BETWEEN 0 AND 359", name="ck_vessel_positions_heading"),
            nullable=True,
        ),
        sa.Column("vessel_status", sa.String(20), server_default="active", nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )

    # =========================================================================
    # Table 6: vessel_voyages - Computed vessel voyages
    # =========================================================================
    op.create_table(
        "vessel_voyages",
        sa.Column("voyage_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("mmsi", sa.String(9), nullable=False),
        sa.Column("departure_port", sa.String(200), nullable=True),
        sa.Column("destination_port", sa.String(200), nullable=True),
        sa.Column("eta", sa.DateTime(timezone=True), nullable=True),
        sa.Column("position_count", sa.Integer, nullable=False),
        sa.Column("track_duration_minutes", sa.Integer, nullable=False),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 7: canonical_entities - Resolved entity records
    # (Created BEFORE entity_mentions to resolve circular FK reference)
    # =========================================================================
    op.create_table(
        "canonical_entities",
        sa.Column("entity_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("entity_type", sa.String(50), nullable=False),
        sa.Column("primary_name", sa.String(500), nullable=False),
        sa.Column("aliases", ARRAY(sa.Text), server_default="{}", nullable=True),
        sa.Column("attributes", JSONB, server_default="{}", nullable=True),
        sa.Column("source_count", sa.Integer, server_default="1", nullable=True),
        sa.Column("scoring_status", sa.String(20), server_default="pending", nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # Add the embedding_vector column using raw SQL (pgvector type)
    op.execute(
        "ALTER TABLE canonical_entities ADD COLUMN embedding_vector vector(384)"
    )

    # =========================================================================
    # Table 8: entity_mentions - Raw entity extractions with embeddings
    # =========================================================================
    op.create_table(
        "entity_mentions",
        sa.Column("mention_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "source_record_id",
            UUID,
            sa.ForeignKey("ingested_records.record_id"),
            nullable=False,
        ),
        sa.Column("entity_text", sa.String(500), nullable=False),
        sa.Column("entity_type", sa.String(50), nullable=False),
        sa.Column(
            "confidence",
            sa.Float,
            sa.CheckConstraint("confidence BETWEEN 0.0 AND 1.0", name="ck_entity_mentions_confidence"),
            nullable=False,
        ),
        sa.Column("span_start", sa.Integer, nullable=False),
        sa.Column("span_end", sa.Integer, nullable=False),
        sa.Column("low_confidence", sa.Boolean, server_default="false", nullable=True),
        sa.Column(
            "canonical_entity_id",
            UUID,
            sa.ForeignKey("canonical_entities.entity_id"),
            nullable=True,
        ),
        sa.Column("extracted_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # Add the embedding_vector column using raw SQL (pgvector type)
    op.execute(
        "ALTER TABLE entity_mentions ADD COLUMN embedding_vector vector(384)"
    )

    # =========================================================================
    # Table 9: entity_provenance - Entity provenance tracking
    # =========================================================================
    op.create_table(
        "entity_provenance",
        sa.Column("provenance_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "canonical_entity_id",
            UUID,
            sa.ForeignKey("canonical_entities.entity_id"),
            nullable=False,
        ),
        sa.Column(
            "mention_id",
            UUID,
            sa.ForeignKey("entity_mentions.mention_id"),
            nullable=False,
        ),
        sa.Column(
            "source_record_id",
            UUID,
            sa.ForeignKey("ingested_records.record_id"),
            nullable=False,
        ),
        sa.Column("source_type", sa.String(50), nullable=False),
        sa.Column("contributed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 10: threat_scores - Entity threat score records
    # =========================================================================
    op.create_table(
        "threat_scores",
        sa.Column("score_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "entity_id",
            UUID,
            sa.ForeignKey("canonical_entities.entity_id"),
            nullable=False,
        ),
        sa.Column(
            "score",
            sa.Integer,
            sa.CheckConstraint("score BETWEEN 0 AND 100", name="ck_threat_scores_score"),
            nullable=False,
        ),
        sa.Column("scoring_status", sa.String(20), nullable=False),
        sa.Column("contributing_factors", JSONB, nullable=False),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 11: threat_score_history - Score change history
    # =========================================================================
    op.create_table(
        "threat_score_history",
        sa.Column("history_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "entity_id",
            UUID,
            sa.ForeignKey("canonical_entities.entity_id"),
            nullable=False,
        ),
        sa.Column("previous_score", sa.Integer, nullable=False),
        sa.Column("new_score", sa.Integer, nullable=False),
        sa.Column("change_magnitude", sa.Integer, nullable=False),
        sa.Column("top_factors", JSONB, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 12: alerts - Generated alerts
    # =========================================================================
    op.create_table(
        "alerts",
        sa.Column("alert_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "severity",
            sa.String(10),
            sa.CheckConstraint(
                "severity IN ('critical', 'high', 'medium', 'low')",
                name="ck_alerts_severity",
            ),
            nullable=False,
        ),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("summary", sa.String(2000), nullable=False),
        sa.Column("trigger_type", sa.String(50), nullable=False),
        sa.Column("source_event_id", sa.String(200), nullable=True),
        sa.Column("entity_references", ARRAY(UUID), server_default="{}", nullable=True),
        sa.Column(
            "composite_alert_id",
            UUID,
            sa.ForeignKey("alerts.alert_id"),
            nullable=True,
        ),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("acknowledged_by", UUID, nullable=True),
        sa.Column("escalated", sa.Boolean, server_default="false", nullable=True),
        sa.Column("notes", sa.String(5000), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 13: alert_audit_trail - Alert action audit trail
    # =========================================================================
    op.create_table(
        "alert_audit_trail",
        sa.Column("audit_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "alert_id",
            UUID,
            sa.ForeignKey("alerts.alert_id"),
            nullable=False,
        ),
        sa.Column("action", sa.String(50), nullable=False),
        sa.Column("analyst_id", UUID, nullable=False),
        sa.Column("notes", sa.String(5000), nullable=True),
        sa.Column("performed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 14: intelligence_reports - LLM-generated intelligence reports
    # =========================================================================
    op.create_table(
        "intelligence_reports",
        sa.Column("report_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("entity_ids", ARRAY(UUID), nullable=False),
        sa.Column("report_type", sa.String(30), nullable=False),
        sa.Column("situation_summary", sa.Text, nullable=False),
        sa.Column("patterns", JSONB, nullable=False),
        sa.Column("hypotheses", JSONB, nullable=False),
        sa.Column("evidence_chains", JSONB, nullable=False),
        sa.Column("recommended_steps", JSONB, nullable=False),
        sa.Column("generation_time_seconds", sa.Float, nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 15: users - Authentication and access control
    # =========================================================================
    op.create_table(
        "users",
        sa.Column("user_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("username", sa.String(100), unique=True, nullable=False),
        sa.Column("password_hash", sa.String(200), nullable=False),
        sa.Column(
            "role",
            sa.String(20),
            sa.CheckConstraint(
                "role IN ('admin', 'analyst', 'viewer')",
                name="ck_users_role",
            ),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
        sa.Column("last_login", sa.DateTime(timezone=True), nullable=True),
    )

    # =========================================================================
    # Table 16: audit_log - System audit log
    # =========================================================================
    op.create_table(
        "audit_log",
        sa.Column("log_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "user_id",
            UUID,
            sa.ForeignKey("users.user_id"),
            nullable=False,
        ),
        sa.Column("action_type", sa.String(100), nullable=False),
        sa.Column("affected_resources", JSONB, nullable=False),
        sa.Column("ip_address", INET, nullable=True),
        sa.Column("performed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Table 17: ingestion_pipelines - Pipeline configuration and status
    # =========================================================================
    op.create_table(
        "ingestion_pipelines",
        sa.Column("pipeline_id", UUID, primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("pipeline_type", sa.String(50), nullable=False),
        sa.Column("config", JSONB, nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="active"),
        sa.Column("last_success_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consecutive_failures", sa.Integer, server_default="0", nullable=True),
        sa.Column("error_count_24h", sa.Integer, server_default="0", nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("NOW()")),
    )

    # =========================================================================
    # Standard B-tree Indexes
    # =========================================================================
    op.create_index("idx_ingested_records_source_type", "ingested_records", ["source_type"])
    op.create_index("idx_ingested_records_ingested_at", "ingested_records", ["ingested_at"])
    op.create_index("idx_entity_mentions_canonical", "entity_mentions", ["canonical_entity_id"])
    op.create_index("idx_entity_mentions_source", "entity_mentions", ["source_record_id"])
    op.create_index("idx_canonical_entities_type", "canonical_entities", ["entity_type"])
    op.create_index("idx_threat_scores_entity", "threat_scores", ["entity_id"])
    op.create_index("idx_threat_scores_computed", "threat_scores", ["computed_at"])
    op.create_index("idx_alerts_severity", "alerts", ["severity"])
    op.create_index("idx_alerts_created", "alerts", ["created_at"])

    # Partial index for unacknowledged alerts
    op.execute(
        "CREATE INDEX idx_alerts_acknowledged ON alerts(acknowledged_at) "
        "WHERE acknowledged_at IS NULL"
    )

    # Composite indexes for time-series queries
    op.create_index("idx_flight_positions_icao", "flight_positions", ["icao24", "recorded_at"])
    op.create_index("idx_vessel_positions_mmsi", "vessel_positions", ["mmsi", "recorded_at"])

    # =========================================================================
    # IVFFlat Indexes for pgvector embedding similarity search
    # =========================================================================
    op.execute(
        "CREATE INDEX idx_entity_mentions_embedding ON entity_mentions "
        "USING ivfflat (embedding_vector vector_cosine_ops)"
    )
    op.execute(
        "CREATE INDEX idx_canonical_entities_embedding ON canonical_entities "
        "USING ivfflat (embedding_vector vector_cosine_ops)"
    )


def downgrade() -> None:
    """Drop all tables and indexes in reverse order."""

    # Drop IVFFlat indexes
    op.execute("DROP INDEX IF EXISTS idx_canonical_entities_embedding")
    op.execute("DROP INDEX IF EXISTS idx_entity_mentions_embedding")

    # Drop composite indexes
    op.drop_index("idx_vessel_positions_mmsi", table_name="vessel_positions")
    op.drop_index("idx_flight_positions_icao", table_name="flight_positions")

    # Drop partial index
    op.execute("DROP INDEX IF EXISTS idx_alerts_acknowledged")

    # Drop standard indexes
    op.drop_index("idx_alerts_created", table_name="alerts")
    op.drop_index("idx_alerts_severity", table_name="alerts")
    op.drop_index("idx_threat_scores_computed", table_name="threat_scores")
    op.drop_index("idx_threat_scores_entity", table_name="threat_scores")
    op.drop_index("idx_canonical_entities_type", table_name="canonical_entities")
    op.drop_index("idx_entity_mentions_source", table_name="entity_mentions")
    op.drop_index("idx_entity_mentions_canonical", table_name="entity_mentions")
    op.drop_index("idx_ingested_records_ingested_at", table_name="ingested_records")
    op.drop_index("idx_ingested_records_source_type", table_name="ingested_records")

    # Drop tables in reverse dependency order
    op.drop_table("ingestion_pipelines")
    op.drop_table("audit_log")
    op.drop_table("users")
    op.drop_table("intelligence_reports")
    op.drop_table("alert_audit_trail")
    op.drop_table("alerts")
    op.drop_table("threat_score_history")
    op.drop_table("threat_scores")
    op.drop_table("entity_provenance")
    op.drop_table("entity_mentions")
    op.drop_table("canonical_entities")
    op.drop_table("vessel_voyages")
    op.drop_table("vessel_positions")
    op.drop_table("flight_routes")
    op.drop_table("flight_positions")
    op.drop_table("social_media_posts")
    op.drop_table("ingested_records")

    # Drop pgvector extension
    op.execute("DROP EXTENSION IF EXISTS vector")
