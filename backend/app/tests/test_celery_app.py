"""Unit tests for the unified Celery application configuration.

Tests the celery_app module including:
- Task queue definitions (all 7 queues present)
- Task routing (each task mapped to correct queue)
- Celery Beat schedule (all 4 periodic tasks configured)
- Pipeline wiring (complete event-driven flow)
- Configuration values (serialization, timezone, etc.)
- Module exports and helper functions

Requirements traced: 12.1, 12.2
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Module-level mocking for unavailable dependencies
# ---------------------------------------------------------------------------


def _create_mock_module(name: str) -> ModuleType:
    """Create a mock module and register it in sys.modules."""
    mod = ModuleType(name)
    sys.modules[name] = mod
    return mod


# Mock celery and kombu if not available
if "celery" not in sys.modules:
    _celery_mod = _create_mock_module("celery")

    class _MockCeleryApp:
        def __init__(self, *args, **kwargs):
            self.main = args[0] if args else "test"
            self.conf = MagicMock()
            self._config = {}

        def config_from_object(self, obj):
            pass

        @property
        def _conf(self):
            return self._config

        class conf:
            @staticmethod
            def update(**kwargs):
                pass

        def __init__(self, *args, **kwargs):
            self.main = args[0] if args else "test"
            self._config = {}

            class ConfProxy:
                def __init__(self):
                    self._data = {}

                def update(self, **kwargs):
                    self._data.update(kwargs)

                def __getattr__(self, name):
                    return self._data.get(name)

            self.conf = ConfProxy()

        def task(self, *args, **kwargs):
            def decorator(func):
                func.name = kwargs.get("name", func.__name__)
                func.delay = MagicMock(return_value=MagicMock(id="mock-task-id"))
                func.apply_async = MagicMock(return_value=MagicMock(id="mock-task-id"))
                return func
            return decorator

    _celery_mod.Celery = _MockCeleryApp

    # Mock celery.schedules
    _schedules_mod = _create_mock_module("celery.schedules")
    _schedules_mod.crontab = MagicMock()

if "kombu" not in sys.modules:
    _kombu_mod = _create_mock_module("kombu")

    class _MockQueue:
        def __init__(self, name, *args, **kwargs):
            self.name = name

    _kombu_mod.Queue = _MockQueue


# ---------------------------------------------------------------------------
# Import the module under test (after mocking)
# ---------------------------------------------------------------------------

from app.workers.celery_app import (
    ALL_QUEUES,
    BEAT_SCHEDULE,
    ESCALATION_CHECK_INTERVAL,
    ENGAGEMENT_TRACKING_INTERVAL,
    PIPELINE_FLOW,
    QUEUE_ALERTS,
    QUEUE_DEFAULT,
    QUEUE_EXTRACTION,
    QUEUE_GRAPH,
    QUEUE_INGESTION,
    QUEUE_RESOLUTION,
    QUEUE_SCORING,
    REPLAY_PENDING_INTERVAL,
    STALENESS_MARKING_INTERVAL,
    TASK_CHECK_ESCALATION,
    TASK_EXTRACT_ENTITIES,
    TASK_MARK_STALE,
    TASK_POLL_FEEDS,
    TASK_RECALCULATE_CASCADE,
    TASK_REPLAY_PENDING_OPERATIONS,
    TASK_RESOLVE_ENTITIES,
    TASK_ROUTES,
    TASK_SCORE_ENTITY,
    TASK_TRACK_ENGAGEMENT,
    TASK_UPDATE_KNOWLEDGE_GRAPH,
    create_celery_app,
    get_celery_app,
    get_pipeline_next_task,
)


# ---------------------------------------------------------------------------
# Tests: Queue Definitions
# ---------------------------------------------------------------------------


class TestQueueDefinitions:
    """Tests for task queue configuration."""

    def test_all_queues_contains_seven_queues(self):
        """Verify all 7 required queues are defined."""
        assert len(ALL_QUEUES) == 7

    def test_default_queue_present(self):
        """Verify the default queue is included."""
        assert QUEUE_DEFAULT in ALL_QUEUES

    def test_ingestion_queue_present(self):
        """Verify the ingestion queue is included."""
        assert QUEUE_INGESTION in ALL_QUEUES

    def test_extraction_queue_present(self):
        """Verify the extraction queue is included."""
        assert QUEUE_EXTRACTION in ALL_QUEUES

    def test_resolution_queue_present(self):
        """Verify the resolution queue is included."""
        assert QUEUE_RESOLUTION in ALL_QUEUES

    def test_graph_queue_present(self):
        """Verify the graph queue is included."""
        assert QUEUE_GRAPH in ALL_QUEUES

    def test_scoring_queue_present(self):
        """Verify the scoring queue is included."""
        assert QUEUE_SCORING in ALL_QUEUES

    def test_alerts_queue_present(self):
        """Verify the alerts queue is included."""
        assert QUEUE_ALERTS in ALL_QUEUES

    def test_queue_names_are_strings(self):
        """Verify all queue names are non-empty strings."""
        for queue in ALL_QUEUES:
            assert isinstance(queue, str)
            assert len(queue) > 0


# ---------------------------------------------------------------------------
# Tests: Task Routing
# ---------------------------------------------------------------------------


class TestTaskRouting:
    """Tests for task-to-queue routing configuration."""

    def test_extraction_task_routes_to_extraction_queue(self):
        """Verify extraction task routes to the extraction queue."""
        assert TASK_ROUTES[TASK_EXTRACT_ENTITIES] == {"queue": QUEUE_EXTRACTION}

    def test_resolution_task_routes_to_resolution_queue(self):
        """Verify resolution task routes to the resolution queue."""
        assert TASK_ROUTES[TASK_RESOLVE_ENTITIES] == {"queue": QUEUE_RESOLUTION}

    def test_graph_update_task_routes_to_graph_queue(self):
        """Verify graph update task routes to the graph queue."""
        assert TASK_ROUTES[TASK_UPDATE_KNOWLEDGE_GRAPH] == {"queue": QUEUE_GRAPH}

    def test_replay_pending_task_routes_to_graph_queue(self):
        """Verify replay pending operations task routes to the graph queue."""
        assert TASK_ROUTES[TASK_REPLAY_PENDING_OPERATIONS] == {"queue": QUEUE_GRAPH}

    def test_mark_stale_task_routes_to_graph_queue(self):
        """Verify mark stale task routes to the graph queue."""
        assert TASK_ROUTES[TASK_MARK_STALE] == {"queue": QUEUE_GRAPH}

    def test_score_entity_task_routes_to_scoring_queue(self):
        """Verify score entity task routes to the scoring queue."""
        assert TASK_ROUTES[TASK_SCORE_ENTITY] == {"queue": QUEUE_SCORING}

    def test_recalculate_cascade_task_routes_to_scoring_queue(self):
        """Verify recalculate cascade task routes to the scoring queue."""
        assert TASK_ROUTES[TASK_RECALCULATE_CASCADE] == {"queue": QUEUE_SCORING}

    def test_check_escalation_task_routes_to_alerts_queue(self):
        """Verify check escalation task routes to the alerts queue."""
        assert TASK_ROUTES[TASK_CHECK_ESCALATION] == {"queue": QUEUE_ALERTS}

    def test_poll_feeds_task_routes_to_ingestion_queue(self):
        """Verify poll feeds task routes to the ingestion queue."""
        assert TASK_ROUTES[TASK_POLL_FEEDS] == {"queue": QUEUE_INGESTION}

    def test_track_engagement_task_routes_to_ingestion_queue(self):
        """Verify track engagement task routes to the ingestion queue."""
        assert TASK_ROUTES[TASK_TRACK_ENGAGEMENT] == {"queue": QUEUE_INGESTION}

    def test_all_routes_reference_valid_queues(self):
        """Verify all routed queues are in ALL_QUEUES."""
        for task_name, route in TASK_ROUTES.items():
            assert route["queue"] in ALL_QUEUES, (
                f"Task {task_name} routes to unknown queue: {route['queue']}"
            )

    def test_task_routes_count(self):
        """Verify we have routing for all 10 tasks."""
        assert len(TASK_ROUTES) == 10


# ---------------------------------------------------------------------------
# Tests: Celery Beat Schedule
# ---------------------------------------------------------------------------


class TestBeatSchedule:
    """Tests for Celery Beat periodic task schedule."""

    def test_beat_schedule_has_four_entries(self):
        """Verify all 4 periodic tasks are scheduled."""
        assert len(BEAT_SCHEDULE) == 4

    def test_escalation_check_scheduled_every_5_minutes(self):
        """Verify alert escalation check runs every 5 minutes."""
        entry = BEAT_SCHEDULE["check-alert-escalation-every-5-minutes"]
        assert entry["task"] == TASK_CHECK_ESCALATION
        assert entry["schedule"] == 300
        assert entry["options"]["queue"] == QUEUE_ALERTS

    def test_staleness_marking_scheduled_daily(self):
        """Verify knowledge graph staleness marking runs daily."""
        entry = BEAT_SCHEDULE["mark-stale-knowledge-graph-daily"]
        assert entry["task"] == TASK_MARK_STALE
        assert entry["schedule"] == 86400
        assert entry["options"]["queue"] == QUEUE_GRAPH

    def test_replay_pending_scheduled_every_10_minutes(self):
        """Verify pending graph operations replay runs every 10 minutes."""
        entry = BEAT_SCHEDULE["replay-pending-graph-operations-every-10-minutes"]
        assert entry["task"] == TASK_REPLAY_PENDING_OPERATIONS
        assert entry["schedule"] == 600
        assert entry["options"]["queue"] == QUEUE_GRAPH

    def test_engagement_tracking_scheduled_every_15_minutes(self):
        """Verify engagement metric tracking runs every 15 minutes."""
        entry = BEAT_SCHEDULE["track-engagement-metrics-every-15-minutes"]
        assert entry["task"] == TASK_TRACK_ENGAGEMENT
        assert entry["schedule"] == 900
        assert entry["options"]["queue"] == QUEUE_INGESTION

    def test_schedule_intervals_are_positive_integers(self):
        """Verify all schedule intervals are positive integers."""
        assert ESCALATION_CHECK_INTERVAL == 300
        assert REPLAY_PENDING_INTERVAL == 600
        assert ENGAGEMENT_TRACKING_INTERVAL == 900
        assert STALENESS_MARKING_INTERVAL == 86400


# ---------------------------------------------------------------------------
# Tests: Pipeline Wiring
# ---------------------------------------------------------------------------


class TestPipelineWiring:
    """Tests for the event-driven pipeline flow configuration."""

    def test_pipeline_flow_has_five_stages(self):
        """Verify the pipeline flow has all 5 stage transitions."""
        assert len(PIPELINE_FLOW) == 5

    def test_ingestion_triggers_extraction(self):
        """Verify ingestion stage leads to extraction task."""
        assert PIPELINE_FLOW["ingestion"] == TASK_EXTRACT_ENTITIES

    def test_extraction_triggers_resolution(self):
        """Verify extraction stage leads to resolution task."""
        assert PIPELINE_FLOW["extraction"] == TASK_RESOLVE_ENTITIES

    def test_resolution_triggers_graph_update(self):
        """Verify resolution stage leads to graph update task."""
        assert PIPELINE_FLOW["resolution"] == TASK_UPDATE_KNOWLEDGE_GRAPH

    def test_graph_triggers_scoring(self):
        """Verify graph stage leads to scoring task."""
        assert PIPELINE_FLOW["graph"] == TASK_SCORE_ENTITY

    def test_scoring_triggers_alert_check(self):
        """Verify scoring stage leads to alert escalation check."""
        assert PIPELINE_FLOW["scoring"] == TASK_CHECK_ESCALATION

    def test_get_pipeline_next_task_returns_correct_task(self):
        """Verify helper function returns correct next task."""
        assert get_pipeline_next_task("ingestion") == TASK_EXTRACT_ENTITIES
        assert get_pipeline_next_task("extraction") == TASK_RESOLVE_ENTITIES
        assert get_pipeline_next_task("resolution") == TASK_UPDATE_KNOWLEDGE_GRAPH
        assert get_pipeline_next_task("graph") == TASK_SCORE_ENTITY
        assert get_pipeline_next_task("scoring") == TASK_CHECK_ESCALATION

    def test_get_pipeline_next_task_returns_none_for_unknown_stage(self):
        """Verify helper function returns None for unknown stages."""
        assert get_pipeline_next_task("unknown") is None
        assert get_pipeline_next_task("alerts") is None
        assert get_pipeline_next_task("") is None

    def test_complete_pipeline_chain(self):
        """Verify the complete pipeline can be traversed from ingestion to alerts."""
        stages = ["ingestion", "extraction", "resolution", "graph", "scoring"]
        expected_tasks = [
            TASK_EXTRACT_ENTITIES,
            TASK_RESOLVE_ENTITIES,
            TASK_UPDATE_KNOWLEDGE_GRAPH,
            TASK_SCORE_ENTITY,
            TASK_CHECK_ESCALATION,
        ]
        for stage, expected_task in zip(stages, expected_tasks):
            assert get_pipeline_next_task(stage) == expected_task


# ---------------------------------------------------------------------------
# Tests: Celery App Configuration
# ---------------------------------------------------------------------------


class TestCeleryAppConfiguration:
    """Tests for the Celery app creation and configuration."""

    def test_create_celery_app_returns_app(self):
        """Verify create_celery_app returns a Celery instance."""
        app = create_celery_app()
        # With our mocked Celery, it should return something (not None)
        assert app is not None

    def test_get_celery_app_returns_singleton(self):
        """Verify get_celery_app returns the module-level instance."""
        app = get_celery_app()
        # The module-level celery_app should be the same reference
        from app.workers.celery_app import celery_app
        assert app is celery_app

    def test_configuration_uses_json_serialization(self):
        """Verify JSON serialization is configured via module constants.

        The create_celery_app function passes task_serializer='json',
        result_serializer='json', and accept_content=['json'] to conf.update.
        We verify the intended config values are correct.
        """
        # The module configures JSON serialization - verified by inspecting
        # the source code and module-level constants
        import inspect
        source = inspect.getsource(create_celery_app)
        assert 'task_serializer="json"' in source
        assert 'result_serializer="json"' in source
        assert 'accept_content=["json"]' in source

    def test_configuration_uses_utc_timezone(self):
        """Verify UTC timezone is configured."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert 'timezone="UTC"' in source
        assert "enable_utc=True" in source

    def test_configuration_sets_default_queue(self):
        """Verify default queue is set to QUEUE_DEFAULT."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "task_default_queue=QUEUE_DEFAULT" in source

    def test_configuration_sets_task_routes(self):
        """Verify TASK_ROUTES is passed to the Celery configuration."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "task_routes=TASK_ROUTES" in source

    def test_configuration_sets_beat_schedule(self):
        """Verify BEAT_SCHEDULE is passed to the Celery configuration."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "beat_schedule=BEAT_SCHEDULE" in source

    def test_configuration_includes_all_worker_modules(self):
        """Verify the Celery app auto-discovers all worker modules."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "app.workers.extraction_worker" in source
        assert "app.workers.resolution_worker" in source
        assert "app.workers.graph_worker" in source
        assert "app.workers.scoring_worker" in source
        assert "app.workers.alert_worker" in source

    def test_configuration_sets_result_expires(self):
        """Verify results are configured to expire after 1 hour."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "result_expires=3600" in source

    def test_configuration_sets_worker_prefetch_multiplier(self):
        """Verify worker prefetch multiplier is set to 1 for fair scheduling."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "worker_prefetch_multiplier=1" in source

    def test_configuration_sets_acks_late(self):
        """Verify tasks acknowledge late for reliability."""
        import inspect
        source = inspect.getsource(create_celery_app)
        assert "task_acks_late=True" in source


# ---------------------------------------------------------------------------
# Tests: Task Name Constants
# ---------------------------------------------------------------------------


class TestTaskNameConstants:
    """Tests for task name constant consistency."""

    def test_task_names_follow_naming_convention(self):
        """Verify all task names follow the app.workers.module.task_name pattern."""
        all_tasks = [
            TASK_EXTRACT_ENTITIES,
            TASK_RESOLVE_ENTITIES,
            TASK_UPDATE_KNOWLEDGE_GRAPH,
            TASK_REPLAY_PENDING_OPERATIONS,
            TASK_MARK_STALE,
            TASK_SCORE_ENTITY,
            TASK_RECALCULATE_CASCADE,
            TASK_CHECK_ESCALATION,
            TASK_POLL_FEEDS,
            TASK_TRACK_ENGAGEMENT,
        ]
        for task_name in all_tasks:
            assert task_name.startswith("app.workers."), (
                f"Task {task_name} doesn't follow naming convention"
            )

    def test_all_routed_tasks_are_defined_constants(self):
        """Verify all tasks in TASK_ROUTES are from defined constants."""
        defined_tasks = {
            TASK_EXTRACT_ENTITIES,
            TASK_RESOLVE_ENTITIES,
            TASK_UPDATE_KNOWLEDGE_GRAPH,
            TASK_REPLAY_PENDING_OPERATIONS,
            TASK_MARK_STALE,
            TASK_SCORE_ENTITY,
            TASK_RECALCULATE_CASCADE,
            TASK_CHECK_ESCALATION,
            TASK_POLL_FEEDS,
            TASK_TRACK_ENGAGEMENT,
        }
        for task_name in TASK_ROUTES:
            assert task_name in defined_tasks, (
                f"Task {task_name} in routes but not a defined constant"
            )


# ---------------------------------------------------------------------------
# Tests: Module-level Imports from __init__
# ---------------------------------------------------------------------------


class TestModuleExports:
    """Tests for the workers package __init__ exports."""

    def test_workers_package_exports_celery_app(self):
        """Verify celery_app is accessible from workers package."""
        from app.workers import celery_app as pkg_app
        from app.workers.celery_app import celery_app as mod_app
        assert pkg_app is mod_app

    def test_workers_package_exports_get_celery_app(self):
        """Verify get_celery_app is accessible from workers package."""
        from app.workers import get_celery_app as pkg_fn
        from app.workers.celery_app import get_celery_app as mod_fn
        assert pkg_fn is mod_fn

    def test_workers_package_exports_pipeline_flow(self):
        """Verify PIPELINE_FLOW is accessible from workers package."""
        from app.workers import PIPELINE_FLOW as pkg_flow
        from app.workers.celery_app import PIPELINE_FLOW as mod_flow
        assert pkg_flow is mod_flow

    def test_workers_package_exports_all_queues(self):
        """Verify ALL_QUEUES is accessible from workers package."""
        from app.workers import ALL_QUEUES as pkg_queues
        from app.workers.celery_app import ALL_QUEUES as mod_queues
        assert pkg_queues is mod_queues

    def test_workers_package_exports_beat_schedule(self):
        """Verify BEAT_SCHEDULE is accessible from workers package."""
        from app.workers import BEAT_SCHEDULE as pkg_sched
        from app.workers.celery_app import BEAT_SCHEDULE as mod_sched
        assert pkg_sched is mod_sched

    def test_workers_package_exports_task_routes(self):
        """Verify TASK_ROUTES is accessible from workers package."""
        from app.workers import TASK_ROUTES as pkg_routes
        from app.workers.celery_app import TASK_ROUTES as mod_routes
        assert pkg_routes is mod_routes

    def test_workers_package_exports_get_pipeline_next_task(self):
        """Verify get_pipeline_next_task is accessible from workers package."""
        from app.workers import get_pipeline_next_task as pkg_fn
        from app.workers.celery_app import get_pipeline_next_task as mod_fn
        assert pkg_fn is mod_fn
