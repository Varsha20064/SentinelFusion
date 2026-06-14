"""Unit tests for the merge service and resolution worker.

Tests analyst-confirmed entity merge, provenance tracking, and the
resolution worker pipeline.

Requirements traced: 6.5, 6.6
"""

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Mock objects for merge_service tests
# ---------------------------------------------------------------------------


class MockCanonicalEntity:
    """Mock CanonicalEntity for testing merge operations."""

    def __init__(
        self,
        entity_id=None,
        primary_name="Test Entity",
        aliases=None,
        source_count=1,
        entity_type="Person",
        embedding_vector=None,
        updated_at=None,
    ):
        self.entity_id = entity_id or uuid.uuid4()
        self.primary_name = primary_name
        self.aliases = aliases or []
        self.source_count = source_count
        self.entity_type = entity_type
        self.embedding_vector = embedding_vector
        self.updated_at = updated_at or datetime.now(timezone.utc)


class MockEntityMention:
    """Mock EntityMention for testing resolution worker."""

    def __init__(
        self,
        mention_id=None,
        entity_text="Test Entity",
        entity_type="Person",
        confidence=0.9,
        span_start=0,
        span_end=11,
        low_confidence=False,
        canonical_entity_id=None,
        source_record_id=None,
        source_type=None,
    ):
        self.mention_id = mention_id or uuid.uuid4()
        self.entity_text = entity_text
        self.entity_type = entity_type
        self.confidence = confidence
        self.span_start = span_start
        self.span_end = span_end
        self.low_confidence = low_confidence
        self.canonical_entity_id = canonical_entity_id
        self.source_record_id = source_record_id or uuid.uuid4()
        self.source_type = source_type


# ---------------------------------------------------------------------------
# Test: merge_canonical_entities validation logic
# ---------------------------------------------------------------------------


class TestMergeCanonicalEntitiesValidation:
    """Test the merge_canonical_entities function's input validation."""

    def test_merge_requires_at_least_two_entity_ids(self):
        """Merge fails with fewer than 2 entity IDs."""
        from app.services.resolution.merge_service import merge_canonical_entities

        db = AsyncMock()
        with pytest.raises(ValueError, match="At least 2 entity_ids"):
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[uuid.uuid4()],
                    target_id=None,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

    def test_merge_fails_with_empty_entity_ids(self):
        """Merge fails with empty entity IDs list."""
        from app.services.resolution.merge_service import merge_canonical_entities

        db = AsyncMock()
        with pytest.raises(ValueError, match="At least 2 entity_ids"):
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[],
                    target_id=None,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

    def test_merge_fails_if_target_not_in_entity_ids(self):
        """Merge fails if target_id is not in entity_ids."""
        from app.services.resolution.merge_service import merge_canonical_entities

        id1, id2, target_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        db = AsyncMock()
        with pytest.raises(ValueError, match="target_id .* must be one of"):
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[id1, id2],
                    target_id=target_id,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

    def test_merge_accepts_target_in_entity_ids(self):
        """Merge does not raise when target_id is in entity_ids (other validation may still fail)."""
        from app.services.resolution.merge_service import merge_canonical_entities

        id1 = uuid.uuid4()
        id2 = uuid.uuid4()
        db = AsyncMock()

        # Will fail later (target entity not found) but should pass the target_id validation
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = None
        db.execute = AsyncMock(return_value=target_result)

        with pytest.raises(ValueError, match="Target entity .* not found"):
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[id1, id2],
                    target_id=id1,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

    def test_merge_uses_first_entity_when_target_is_none(self):
        """When target_id is None, uses first entity_id as target."""
        from app.services.resolution.merge_service import merge_canonical_entities

        id1 = uuid.uuid4()
        id2 = uuid.uuid4()
        db = AsyncMock()

        # Mock: target not found (triggers error but proves id1 was used as target)
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = None
        db.execute = AsyncMock(return_value=target_result)

        with pytest.raises(ValueError, match=str(id1)):
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[id1, id2],
                    target_id=None,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )


# ---------------------------------------------------------------------------
# Test: merge_canonical_entities merge logic (patching SQLAlchemy operations)
# ---------------------------------------------------------------------------


class TestMergeCanonicalEntitiesLogic:
    """Test the merge logic with mocked SQLAlchemy operations."""

    def _patch_all(self):
        """Return patches for select, update, delete, and model classes."""
        patches = {}

        # Create mock model classes with chainable attributes
        mock_ce = MagicMock()
        mock_ce.entity_id = MagicMock()
        mock_ce.entity_id.in_ = MagicMock(return_value=MagicMock())
        mock_ce.entity_id.__eq__ = MagicMock(return_value=MagicMock())

        mock_em = MagicMock()
        mock_em.canonical_entity_id = MagicMock()
        mock_em.canonical_entity_id.in_ = MagicMock(return_value=MagicMock())

        mock_ep = MagicMock()
        mock_ep.canonical_entity_id = MagicMock()
        mock_ep.canonical_entity_id.in_ = MagicMock(return_value=MagicMock())

        patches["ce"] = patch(
            "app.services.resolution.merge_service.CanonicalEntity", mock_ce
        )
        patches["em"] = patch(
            "app.services.resolution.merge_service.EntityMention", mock_em
        )
        patches["ep"] = patch(
            "app.services.resolution.merge_service.EntityProvenance", mock_ep
        )

        # select/update/delete need to return chainable mocks
        mock_select_stmt = MagicMock()
        mock_select_stmt.where = MagicMock(return_value=mock_select_stmt)
        patches["select"] = patch(
            "app.services.resolution.merge_service.select",
            return_value=mock_select_stmt,
        )

        mock_update_stmt = MagicMock()
        mock_update_stmt.where = MagicMock(return_value=mock_update_stmt)
        mock_update_stmt.values = MagicMock(return_value=mock_update_stmt)
        patches["update"] = patch(
            "app.services.resolution.merge_service.update",
            return_value=mock_update_stmt,
        )

        mock_delete_stmt = MagicMock()
        mock_delete_stmt.where = MagicMock(return_value=mock_delete_stmt)
        patches["delete"] = patch(
            "app.services.resolution.merge_service.delete",
            return_value=mock_delete_stmt,
        )

        return patches

    def test_merge_updates_aliases_as_union(self):
        """Merged entity aliases are the union of all entity names (minus target primary_name)."""
        from app.services.resolution.merge_service import merge_canonical_entities

        target = MockCanonicalEntity(
            entity_id=uuid.uuid4(),
            primary_name="John Smith",
            aliases=["J. Smith"],
            source_count=3,
        )
        source = MockCanonicalEntity(
            entity_id=uuid.uuid4(),
            primary_name="Johnny Smith",
            aliases=["J.S."],
            source_count=2,
        )

        db = AsyncMock()
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = target
        source_result = MagicMock()
        source_scalars = MagicMock()
        source_scalars.all.return_value = [source]
        source_result.scalars.return_value = source_scalars
        db.execute = AsyncMock(side_effect=[
            target_result, source_result, None, None, None,
        ])
        db.commit = AsyncMock()

        patches = self._patch_all()
        with patches["ce"], patches["em"], patches["ep"], patches["select"], patches["update"], patches["delete"]:
            result = asyncio.run(
                merge_canonical_entities(
                    entity_ids=[target.entity_id, source.entity_id],
                    target_id=target.entity_id,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

        assert result == str(target.entity_id)
        expected_aliases = {"J. Smith", "J.S.", "Johnny Smith"}
        assert set(target.aliases) == expected_aliases

    def test_merge_sums_source_counts(self):
        """Merged entity has source_count = sum of all entities' source counts."""
        from app.services.resolution.merge_service import merge_canonical_entities

        target = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="Entity A", source_count=5)
        source1 = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="Entity B", source_count=3)
        source2 = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="Entity C", source_count=7)

        db = AsyncMock()
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = target
        source_result = MagicMock()
        source_scalars = MagicMock()
        source_scalars.all.return_value = [source1, source2]
        source_result.scalars.return_value = source_scalars
        db.execute = AsyncMock(side_effect=[
            target_result, source_result, None, None, None,
        ])
        db.commit = AsyncMock()

        patches = self._patch_all()
        with patches["ce"], patches["em"], patches["ep"], patches["select"], patches["update"], patches["delete"]:
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[target.entity_id, source1.entity_id, source2.entity_id],
                    target_id=target.entity_id,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

        assert target.source_count == 15

    def test_merge_updates_timestamp(self):
        """Merged entity has updated_at set to current UTC time."""
        from app.services.resolution.merge_service import merge_canonical_entities

        old_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
        target = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="A", source_count=1, updated_at=old_time)
        source = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="B", source_count=1)

        db = AsyncMock()
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = target
        source_result = MagicMock()
        source_scalars = MagicMock()
        source_scalars.all.return_value = [source]
        source_result.scalars.return_value = source_scalars
        db.execute = AsyncMock(side_effect=[
            target_result, source_result, None, None, None,
        ])
        db.commit = AsyncMock()

        patches = self._patch_all()
        with patches["ce"], patches["em"], patches["ep"], patches["select"], patches["update"], patches["delete"]:
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[target.entity_id, source.entity_id],
                    target_id=target.entity_id,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

        assert target.updated_at > old_time

    def test_merge_commits_transaction(self):
        """Merge commits the database transaction on success."""
        from app.services.resolution.merge_service import merge_canonical_entities

        target = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="A", source_count=1)
        source = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="B", source_count=1)

        db = AsyncMock()
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = target
        source_result = MagicMock()
        source_scalars = MagicMock()
        source_scalars.all.return_value = [source]
        source_result.scalars.return_value = source_scalars
        db.execute = AsyncMock(side_effect=[
            target_result, source_result, None, None, None,
        ])
        db.commit = AsyncMock()

        patches = self._patch_all()
        with patches["ce"], patches["em"], patches["ep"], patches["select"], patches["update"], patches["delete"]:
            asyncio.run(
                merge_canonical_entities(
                    entity_ids=[target.entity_id, source.entity_id],
                    target_id=target.entity_id,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

        db.commit.assert_called_once()

    def test_merge_returns_target_entity_id_as_string(self):
        """Merge returns the target entity_id as a string."""
        from app.services.resolution.merge_service import merge_canonical_entities

        target = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="A", source_count=1)
        source = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="B", source_count=1)

        db = AsyncMock()
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = target
        source_result = MagicMock()
        source_scalars = MagicMock()
        source_scalars.all.return_value = [source]
        source_result.scalars.return_value = source_scalars
        db.execute = AsyncMock(side_effect=[
            target_result, source_result, None, None, None,
        ])
        db.commit = AsyncMock()

        patches = self._patch_all()
        with patches["ce"], patches["em"], patches["ep"], patches["select"], patches["update"], patches["delete"]:
            result = asyncio.run(
                merge_canonical_entities(
                    entity_ids=[target.entity_id, source.entity_id],
                    target_id=target.entity_id,
                    analyst_id=uuid.uuid4(),
                    db=db,
                )
            )

        assert result == str(target.entity_id)
        uuid.UUID(result)

    def test_merge_fails_if_source_entities_missing(self):
        """Merge fails if source entities are not found in the database."""
        from app.services.resolution.merge_service import merge_canonical_entities

        target = MockCanonicalEntity(entity_id=uuid.uuid4(), primary_name="A", source_count=1)
        missing_id = uuid.uuid4()

        db = AsyncMock()
        target_result = MagicMock()
        target_result.scalar_one_or_none.return_value = target
        source_result = MagicMock()
        source_scalars = MagicMock()
        source_scalars.all.return_value = []
        source_result.scalars.return_value = source_scalars
        db.execute = AsyncMock(side_effect=[target_result, source_result])

        patches = self._patch_all()
        with patches["ce"], patches["em"], patches["ep"], patches["select"], patches["update"], patches["delete"]:
            with pytest.raises(ValueError, match="Source entities not found"):
                asyncio.run(
                    merge_canonical_entities(
                        entity_ids=[target.entity_id, missing_id],
                        target_id=target.entity_id,
                        analyst_id=uuid.uuid4(),
                        db=db,
                    )
                )


# ---------------------------------------------------------------------------
# Test: record_provenance
# ---------------------------------------------------------------------------


class TestRecordProvenance:
    """Test the record_provenance function."""

    def test_creates_provenance_record(self):
        """record_provenance creates and stores an EntityProvenance record."""
        from app.services.resolution.merge_service import record_provenance

        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()

        canonical_entity_id = uuid.uuid4()
        mention_id = uuid.uuid4()
        source_record_id = uuid.uuid4()
        source_type = "news"

        result = asyncio.run(
            record_provenance(
                canonical_entity_id=canonical_entity_id,
                mention_id=mention_id,
                source_record_id=source_record_id,
                source_type=source_type,
                db=db,
            )
        )

        # Should return a valid UUID string
        assert result is not None
        uuid.UUID(result)  # Should not raise

        # Should add provenance to session
        db.add.assert_called_once()
        db.flush.assert_called_once()

    def test_provenance_record_has_correct_fields(self):
        """The provenance record has all required fields set."""
        from app.services.resolution.merge_service import record_provenance

        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()

        canonical_entity_id = uuid.uuid4()
        mention_id = uuid.uuid4()
        source_record_id = uuid.uuid4()
        source_type = "social_media"

        asyncio.run(
            record_provenance(
                canonical_entity_id=canonical_entity_id,
                mention_id=mention_id,
                source_record_id=source_record_id,
                source_type=source_type,
                db=db,
            )
        )

        # Check the object that was added to the session
        added_obj = db.add.call_args[0][0]
        assert added_obj.canonical_entity_id == canonical_entity_id
        assert added_obj.mention_id == mention_id
        assert added_obj.source_record_id == source_record_id
        assert added_obj.source_type == "social_media"
        assert added_obj.contributed_at is not None

    def test_provenance_contributed_at_is_utc(self):
        """The contributed_at timestamp is in UTC."""
        from app.services.resolution.merge_service import record_provenance

        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()

        asyncio.run(
            record_provenance(
                canonical_entity_id=uuid.uuid4(),
                mention_id=uuid.uuid4(),
                source_record_id=uuid.uuid4(),
                source_type="flight",
                db=db,
            )
        )

        added_obj = db.add.call_args[0][0]
        assert added_obj.contributed_at.tzinfo is not None

    def test_provenance_returns_different_id_each_time(self):
        """Each call returns a unique provenance ID."""
        from app.services.resolution.merge_service import record_provenance

        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()

        result1 = asyncio.run(
            record_provenance(
                canonical_entity_id=uuid.uuid4(),
                mention_id=uuid.uuid4(),
                source_record_id=uuid.uuid4(),
                source_type="news",
                db=db,
            )
        )

        result2 = asyncio.run(
            record_provenance(
                canonical_entity_id=uuid.uuid4(),
                mention_id=uuid.uuid4(),
                source_record_id=uuid.uuid4(),
                source_type="news",
                db=db,
            )
        )

        assert result1 != result2


# ---------------------------------------------------------------------------
# Test: resolve_mention (resolution worker core logic)
# ---------------------------------------------------------------------------


class TestResolveMention:
    """Test the resolve_mention function."""

    def test_returns_failed_when_mention_not_found(self):
        """Returns failed status when mention is not found."""
        from app.workers.resolution_worker import resolve_mention

        mention_id = str(uuid.uuid4())

        async def load_mention(uid):
            return None

        result = asyncio.run(
            resolve_mention(
                mention_id,
                load_mention=load_mention,
                resolver=MagicMock(),
                update_mention=AsyncMock(),
                record_provenance_fn=AsyncMock(),
            )
        )

        assert result["status"] == "failed"
        assert "not found" in result["error"].lower()

    def test_skips_already_resolved_mentions(self):
        """Skips mentions that already have a canonical_entity_id."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention(canonical_entity_id=uuid.uuid4())

        async def load_mention(uid):
            return mention

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=MagicMock(),
                update_mention=AsyncMock(),
                record_provenance_fn=AsyncMock(),
            )
        )

        assert result["status"] == "already_resolved"

    def test_skips_low_confidence_mentions(self):
        """Skips mentions flagged as low confidence."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention(low_confidence=True)

        async def load_mention(uid):
            return mention

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=MagicMock(),
                update_mention=AsyncMock(),
                record_provenance_fn=AsyncMock(),
            )
        )

        assert result["status"] == "skipped_low_confidence"

    def test_handles_unresolved_result(self):
        """Reports unresolved status when resolver returns UNRESOLVED."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention()

        async def load_mention(uid):
            return mention

        mock_result = MagicMock()
        mock_result.action.value = "UNRESOLVED"
        mock_result.flag_reason = "Embedding failed"

        mock_resolver = MagicMock()
        mock_resolver.resolve = AsyncMock(return_value=mock_result)

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=mock_resolver,
                update_mention=AsyncMock(),
                record_provenance_fn=AsyncMock(),
            )
        )

        assert result["status"] == "unresolved"
        assert result["flag_reason"] == "Embedding failed"

    def test_handles_flagged_for_review_result(self):
        """Reports flagged status when resolver flags for analyst review."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention()

        async def load_mention(uid):
            return mention

        mock_result = MagicMock()
        mock_result.action.value = "FLAGGED_FOR_REVIEW"
        mock_result.flag_reason = "Multiple candidates"
        mock_result.candidates = [MagicMock(), MagicMock()]

        mock_resolver = MagicMock()
        mock_resolver.resolve = AsyncMock(return_value=mock_result)

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=mock_resolver,
                update_mention=AsyncMock(),
                record_provenance_fn=AsyncMock(),
            )
        )

        assert result["status"] == "flagged_for_review"
        assert result["candidate_count"] == 2

    def test_merged_action_updates_mention_and_records_provenance(self):
        """MERGED action updates mention and records provenance."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention()
        canonical_entity_id = str(uuid.uuid4())
        provenance_id = str(uuid.uuid4())

        async def load_mention(uid):
            return mention

        mock_result = MagicMock()
        mock_result.action.value = "MERGED"
        mock_result.canonical_entity_id = canonical_entity_id

        mock_resolver = MagicMock()
        mock_resolver.resolve = AsyncMock(return_value=mock_result)

        update_mention = AsyncMock()

        async def record_prov_fn(**kwargs):
            return provenance_id

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=mock_resolver,
                update_mention=update_mention,
                record_provenance_fn=record_prov_fn,
            )
        )

        assert result["status"] == "merged"
        assert result["canonical_entity_id"] == canonical_entity_id
        assert result["provenance_id"] == provenance_id
        update_mention.assert_called_once_with(mention, canonical_entity_id)

    def test_created_action_updates_mention_and_records_provenance(self):
        """CREATED action updates mention and records provenance."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention()
        canonical_entity_id = str(uuid.uuid4())
        provenance_id = str(uuid.uuid4())

        async def load_mention(uid):
            return mention

        mock_result = MagicMock()
        mock_result.action.value = "CREATED"
        mock_result.canonical_entity_id = canonical_entity_id

        mock_resolver = MagicMock()
        mock_resolver.resolve = AsyncMock(return_value=mock_result)

        update_mention = AsyncMock()

        async def record_prov_fn(**kwargs):
            return provenance_id

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=mock_resolver,
                update_mention=update_mention,
                record_provenance_fn=record_prov_fn,
            )
        )

        assert result["status"] == "created"
        assert result["canonical_entity_id"] == canonical_entity_id
        assert result["provenance_id"] == provenance_id

    def test_handles_no_canonical_entity_id_in_result(self):
        """Reports failed when resolver returns action but no canonical_entity_id."""
        from app.workers.resolution_worker import resolve_mention

        mention = MockEntityMention()

        async def load_mention(uid):
            return mention

        mock_result = MagicMock()
        mock_result.action.value = "MERGED"
        mock_result.canonical_entity_id = None

        mock_resolver = MagicMock()
        mock_resolver.resolve = AsyncMock(return_value=mock_result)

        result = asyncio.run(
            resolve_mention(
                str(mention.mention_id),
                load_mention=load_mention,
                resolver=mock_resolver,
                update_mention=AsyncMock(),
                record_provenance_fn=AsyncMock(),
            )
        )

        assert result["status"] == "failed"
        assert "No canonical_entity_id" in result["error"]


# ---------------------------------------------------------------------------
# Test: Resolution worker task configuration
# ---------------------------------------------------------------------------


class TestResolutionWorkerConfig:
    """Test resolution worker task name and queue configuration."""

    def test_task_name(self):
        """Task name follows the project convention."""
        from app.workers.resolution_worker import TASK_NAME

        assert TASK_NAME == "app.workers.resolution_worker.resolve_entities_task"

    def test_task_queue(self):
        """Task is routed to the 'resolution' queue."""
        from app.workers.resolution_worker import TASK_QUEUE

        assert TASK_QUEUE == "resolution"


# ---------------------------------------------------------------------------
# Test: _resolve_entities_task_impl error handling
# ---------------------------------------------------------------------------


class TestResolveEntitiesTaskImpl:
    """Test the task implementation error handling."""

    @patch("app.workers.resolution_worker._run_async")
    def test_returns_error_on_pipeline_failure(self, mock_run_async):
        """Returns error dict when pipeline raises an exception."""
        from app.workers.resolution_worker import _resolve_entities_task_impl

        mock_run_async.side_effect = RuntimeError("Pipeline failed")

        result = _resolve_entities_task_impl(
            mention_ids=["test-id"],
            source_record_id="test-record",
        )

        assert result["status"] == "failed"
        assert "Pipeline failed" in result["error"]

    @patch("app.workers.resolution_worker._run_async")
    def test_empty_mention_ids_returns_results(self, mock_run_async):
        """Returns results from pipeline when no mention IDs are provided."""
        from app.workers.resolution_worker import _resolve_entities_task_impl

        mock_run_async.return_value = {
            "source_record_id": "test",
            "mention_count": 0,
            "results": [],
        }

        result = _resolve_entities_task_impl(
            mention_ids=[],
            source_record_id="test",
        )

        assert result["mention_count"] == 0
        assert result["results"] == []

    @patch("app.workers.resolution_worker._run_async")
    def test_returns_mention_count(self, mock_run_async):
        """Returns the correct mention count in results."""
        from app.workers.resolution_worker import _resolve_entities_task_impl

        mock_run_async.return_value = {
            "source_record_id": "test-record",
            "mention_count": 3,
            "results": [{"status": "merged"}, {"status": "created"}, {"status": "merged"}],
        }

        result = _resolve_entities_task_impl(
            mention_ids=["a", "b", "c"],
            source_record_id="test-record",
        )

        assert result["mention_count"] == 3
        assert len(result["results"]) == 3


# ---------------------------------------------------------------------------
# Test: Module import and exports
# ---------------------------------------------------------------------------


class TestModuleExports:
    """Test that the resolution package exports are correct."""

    def test_merge_service_exports_from_package(self):
        """merge_canonical_entities and record_provenance are exported."""
        from app.services.resolution import (
            merge_canonical_entities,
            record_provenance,
        )

        assert callable(merge_canonical_entities)
        assert callable(record_provenance)

    def test_entity_resolver_still_exported(self):
        """EntityResolver and ResolutionCandidate are still exported."""
        from app.services.resolution import EntityResolver, ResolutionCandidate

        assert EntityResolver is not None
        assert ResolutionCandidate is not None


# ---------------------------------------------------------------------------
# Test: _get_source_type helper
# ---------------------------------------------------------------------------


class TestGetSourceType:
    """Test the _get_source_type helper function."""

    def test_returns_source_type_from_mention(self):
        """Returns source_type when mention has the attribute."""
        from app.workers.resolution_worker import _get_source_type

        mention = MockEntityMention(source_type="news")
        assert _get_source_type(mention) == "news"

    def test_returns_unknown_when_no_source_type(self):
        """Returns 'unknown' when mention has no source_type."""
        from app.workers.resolution_worker import _get_source_type

        mention = MockEntityMention(source_type=None)
        assert _get_source_type(mention) == "unknown"

    def test_returns_unknown_when_attribute_missing(self):
        """Returns 'unknown' when mention has no source_type attribute."""
        from app.workers.resolution_worker import _get_source_type

        class PlainObject:
            pass

        obj = PlainObject()
        assert _get_source_type(obj) == "unknown"
