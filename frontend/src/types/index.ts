/**
 * Core TypeScript type definitions for SentinelFusion Dashboard.
 * These types mirror the backend API response schemas.
 */

// ============================================================
// Entity Types
// ============================================================

export type EntityType =
  | "Person"
  | "Organization"
  | "Location"
  | "Vessel"
  | "Aircraft"
  | "Event";

export interface CanonicalEntity {
  entity_id: string;
  entity_type: EntityType;
  primary_name: string;
  aliases: string[];
  attributes: Record<string, unknown>;
  threat_score: number;
  scoring_status: ScoringStatus;
  source_count: number;
  created_at: string;
  updated_at: string;
}

export type ScoringStatus = "scored" | "insufficient_data" | "pending";

export interface EntityRelationship {
  relationship_id: string;
  source_entity_id: string;
  target_entity_id: string;
  relationship_type: RelationshipType;
  confidence: number;
  weight: number;
  source_references: string[];
  stale: boolean;
  created_at: string;
  last_updated: string;
}

export type RelationshipType =
  | "associated_with"
  | "travels_with"
  | "located_at"
  | "owned_by"
  | "employed_by"
  | "communicates_with"
  | "related_to";

export interface EntityProvenance {
  provenance_id: string;
  canonical_entity_id: string;
  mention_id: string;
  source_record_id: string;
  source_type: string;
  contributed_at: string;
}

export interface EntityProfile {
  entity: CanonicalEntity;
  provenance: EntityProvenance[];
  relationships: EntityRelationship[];
  threat_score_breakdown: ThreatScoreBreakdown | null;
  timeline: ActivityTimelineEntry[];
}

// ============================================================
// Threat Scoring Types
// ============================================================

export interface ThreatScoreBreakdown {
  entity_id: string;
  score: number;
  scoring_status: ScoringStatus;
  contributing_factors: ScoringFactor[];
  computed_at: string;
}

export interface ScoringFactor {
  category: IndicatorCategory;
  raw_value: number;
  weight: number;
  contribution: number;
  description: string;
}

export type IndicatorCategory =
  | "behavioral_patterns"
  | "relationship_network"
  | "historical_activity"
  | "source_reliability"
  | "temporal_recency";

export interface ThreatScoreHistory {
  history_id: string;
  entity_id: string;
  previous_score: number;
  new_score: number;
  change_magnitude: number;
  top_factors: ScoringFactor[];
  recorded_at: string;
}

// ============================================================
// Alert Types
// ============================================================

export type AlertSeverity = "critical" | "high" | "medium" | "low";

export type AlertTriggerType =
  | "threat_score_threshold"
  | "new_relationship"
  | "geo_boundary_crossing"
  | "signal_loss"
  | "dark_vessel"
  | "llm_critical_finding";

export interface Alert {
  alert_id: string;
  severity: AlertSeverity;
  title: string;
  summary: string;
  trigger_type: AlertTriggerType;
  source_event_id: string | null;
  entity_references: string[];
  composite_alert_id: string | null;
  acknowledged_at: string | null;
  acknowledged_by: string | null;
  escalated: boolean;
  notes: string | null;
  created_at: string;
}

export interface AlertAcknowledgement {
  alert_id: string;
  analyst_id: string;
  notes: string;
}

// ============================================================
// Intelligence Report Types
// ============================================================

export type ConfidenceLevel = "low" | "medium" | "high";

export interface Hypothesis {
  hypothesis_id: string;
  statement: string;
  confidence: ConfidenceLevel;
  supporting_sources: SourceCitation[];
  source_categories: string[];
}

export interface SourceCitation {
  record_id: string;
  source_type: string;
  excerpt: string;
}

export interface IntelligenceReport {
  report_id: string;
  entity_ids: string[];
  report_type: string;
  situation_summary: string;
  patterns: IdentifiedPattern[];
  hypotheses: Hypothesis[];
  evidence_chains: EvidenceChain[];
  recommended_steps: string[];
  generation_time_seconds: number;
  generated_at: string;
}

export interface IdentifiedPattern {
  pattern_id: string;
  description: string;
  entities_involved: string[];
  confidence: number;
}

export interface EvidenceChain {
  chain_id: string;
  hypothesis_id: string;
  links: EvidenceLink[];
}

export interface EvidenceLink {
  source_record_id: string;
  source_type: string;
  summary: string;
  timestamp: string;
}

// ============================================================
// Knowledge Graph Visualization Types
// ============================================================

export interface GraphNode {
  id: string;
  label: string;
  type: EntityType;
  threat_score: number;
  source_count: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  relationship_type: RelationshipType;
  confidence: number;
  weight: number;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  total_nodes: number;
  total_edges: number;
}

// ============================================================
// Activity Timeline Types
// ============================================================

export interface ActivityTimelineEntry {
  timestamp: string;
  event_type: string;
  description: string;
  source_record_id: string | null;
  source_type: string | null;
}

// ============================================================
// Search and Filter Types
// ============================================================

export interface EntitySearchParams {
  query?: string;
  entity_type?: EntityType;
  threat_score_min?: number;
  threat_score_max?: number;
  bounding_box?: BoundingBox;
  time_range_start?: string;
  time_range_end?: string;
  data_source?: string;
  limit?: number;
  offset?: number;
}

export interface BoundingBox {
  min_lat: number;
  max_lat: number;
  min_lon: number;
  max_lon: number;
}

export interface SearchResult {
  entities: CanonicalEntity[];
  total_count: number;
  limit: number;
  offset: number;
}

// ============================================================
// WebSocket Event Types
// ============================================================

export type WebSocketEventType =
  | "alert_created"
  | "alert_acknowledged"
  | "entity_updated"
  | "graph_updated"
  | "connection_status";

export interface WebSocketEvent {
  type: WebSocketEventType;
  payload: unknown;
  timestamp: string;
}

export interface AlertCreatedEvent {
  type: "alert_created";
  payload: Alert;
  timestamp: string;
}

export interface AlertAcknowledgedEvent {
  type: "alert_acknowledged";
  payload: { alert_id: string; acknowledged_by: string };
  timestamp: string;
}

export interface EntityUpdatedEvent {
  type: "entity_updated";
  payload: { entity_id: string; changes: Partial<CanonicalEntity> };
  timestamp: string;
}

// ============================================================
// Pipeline Types
// ============================================================

export type PipelineStatus = "active" | "degraded" | "disabled" | "error";

export interface IngestionPipeline {
  pipeline_id: string;
  pipeline_type: string;
  config: Record<string, unknown>;
  status: PipelineStatus;
  last_success_at: string | null;
  consecutive_failures: number;
  error_count_24h: number;
  created_at: string;
}

export interface PipelineMetrics {
  pipeline_id: string;
  throughput_records_per_min: number;
  latency_min_ms: number;
  latency_max_ms: number;
  latency_avg_ms: number;
  error_rate_percent: number;
  queue_depth: number;
}

// ============================================================
// User / Auth Types
// ============================================================

export type UserRole = "admin" | "analyst" | "viewer";

export interface User {
  user_id: string;
  username: string;
  role: UserRole;
  created_at: string;
  last_login: string | null;
}

export interface AuthTokens {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
}
