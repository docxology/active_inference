"""Integration tests for the Flask platform server (``platform/serve.py``)."""

import importlib.util
from pathlib import Path

import pytest

SERVE_PATH = Path(__file__).resolve().parents[2] / "platform" / "serve.py"


@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location("platform_serve", SERVE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.app.config.update(TESTING=True)
    return module.app.test_client()


def test_index_page(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert b"Active Inference Knowledge Environment" in response.data


def test_learn_page_lists_paths(client) -> None:
    response = client.get("/learn")
    assert response.status_code == 200
    body = response.data.decode()
    assert "Learning Paths" in body
    assert "Complete Foundations Track" in body


@pytest.mark.parametrize(
    "path",
    ["/search", "/visualize", "/research", "/about", "/learn/foundations_complete"],
)
def test_html_routes_render(client, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert b"Error" not in response.data[:500]


def test_knowledge_node_page_renders(client) -> None:
    response = client.get("/knowledge/fep_introduction")
    assert response.status_code == 200
    assert b"Free Energy Principle" in response.data


def test_stats_api(client) -> None:
    response = client.get("/api/knowledge/stats")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["total_nodes"] > 0
    assert payload["total_paths"] == 30


def test_search_api_and_filter(client) -> None:
    response = client.get("/api/search?q=entropy")
    assert response.status_code == 200
    assert response.get_json()["total_results"] > 0

    response = client.get("/search?q=entropy&type=mathematics")
    assert response.status_code == 200
