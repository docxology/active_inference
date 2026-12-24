"""Regression tests for audit issues #35 and #36."""

import json
import logging
from pathlib import Path

import pytest

from active_inference.knowledge.repository import (
    ContentType,
    KnowledgeRepository,
    KnowledgeRepositoryConfig,
)

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


def _node(node_id: str, content_type: str = "foundation") -> dict:
    return {
        "id": node_id,
        "title": f"Node {node_id}",
        "content_type": content_type,
        "difficulty": "beginner",
        "description": "Test node",
        "prerequisites": [],
        "tags": ["test"],
        "learning_objectives": ["test objective"],
        "content": {"overview": "Test overview"},
        "metadata": {"version": "1.0"},
    }


class TestLearningPathsLoaded:
    def test_shipped_learning_paths_are_loaded(self) -> None:
        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=KNOWLEDGE_DIR, auto_index=False)
        )
        paths = repo.get_learning_paths()
        assert len(paths) == 30
        assert all(path.nodes for path in paths)
        assert repo.get_learning_path("foundations_complete") is not None

    def test_tracks_are_flattened_into_nodes(self, tmp_path: Path) -> None:
        data = {
            "learning_paths": [
                {
                    "id": "tracked",
                    "title": "Tracked Path",
                    "description": "A path using tracks",
                    "difficulty": "intermediate",
                    "estimated_hours": 5,
                    "tracks": [
                        {"id": "t1", "nodes": ["a", "b"]},
                        {"id": "t2", "nodes": ["b", "c"]},
                    ],
                }
            ]
        }
        (tmp_path / "learning_paths.json").write_text(json.dumps(data))

        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=tmp_path, auto_index=False)
        )
        path = repo.get_learning_path("tracked")
        assert path is not None
        assert path.name == "Tracked Path"
        assert path.nodes == ["a", "b", "c"]


class TestDuplicateNodeIds:
    def test_duplicate_ids_are_reported_and_not_overwritten(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        implementations = tmp_path / "implementations"
        applications = tmp_path / "applications"
        implementations.mkdir()
        applications.mkdir()
        (implementations / "dup.json").write_text(
            json.dumps(_node("dup", "implementation"))
        )
        (applications / "dup.json").write_text(json.dumps(_node("dup", "application")))

        with caplog.at_level(logging.ERROR):
            repo = KnowledgeRepository(
                KnowledgeRepositoryConfig(root_path=tmp_path, auto_index=False)
            )

        assert "Duplicate knowledge node ID 'dup'" in caplog.text
        assert repo.get_node("dup") is not None

    def test_control_systems_concepts_are_distinct(self) -> None:
        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=KNOWLEDGE_DIR, auto_index=False)
        )
        implementation = repo.get_node("control_systems_implementation")
        engineering = repo.get_node("control_systems_engineering")
        assert implementation is not None
        assert engineering is not None
        assert implementation.content_type is ContentType.IMPLEMENTATION
        assert engineering.content_type is ContentType.APPLICATION


class TestShippedKnowledgeGraph:
    def test_shipped_graph_has_no_prerequisite_cycles(self) -> None:
        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=KNOWLEDGE_DIR, auto_index=False)
        )
        assert repo.validate_repository()["circular_dependencies"] == []

    def test_all_shipped_learning_paths_validate(self) -> None:
        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=KNOWLEDGE_DIR, auto_index=False)
        )
        invalid = {
            path.id: repo.validate_learning_path(path.id)
            for path in repo.get_learning_paths()
            if not repo.validate_learning_path(path.id)["valid"]
        }
        assert invalid == {}


class TestMathematicsConstruction:
    def test_constructs_against_shipped_repository(self) -> None:
        from active_inference.knowledge.mathematics import Mathematics

        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=KNOWLEDGE_DIR, auto_index=False)
        )
        existing = repo.get_node("graphical_models")
        assert existing is not None

        maths = Mathematics(repo)

        assert maths.repository is repo
        # Existing shipped definitions are left untouched.
        assert repo.get_node("graphical_models").title == existing.title
        # Built-in definitions not present in the shipped tree are inserted.
        for node_id in [
            "probability_basics",
            "bayesian_mathematics",
            "entropy_mathematics",
            "variational_free_energy",
            "dynamical_systems_basics",
        ]:
            assert repo.get_node(node_id) is not None

    def test_malformed_definition_does_not_partially_mutate(
        self, tmp_path: Path
    ) -> None:
        from active_inference.knowledge.mathematics import Mathematics

        repo = KnowledgeRepository(
            KnowledgeRepositoryConfig(root_path=tmp_path, auto_index=False)
        )
        maths = Mathematics.__new__(Mathematics)
        maths.repository = repo
        valid = _node("builtin_ok")
        malformed = {"id": "builtin_bad"}

        with pytest.raises(ValueError, match="builtin_bad"):
            maths._save_nodes_to_repository([valid, malformed])

        assert repo._nodes == {}
