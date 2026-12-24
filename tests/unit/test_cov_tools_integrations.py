"""Behavioural tests for active_inference.applications.integrations."""

from typing import Any, Callable, List

import httpx

from active_inference.applications.integrations import (
    APIConnector,
    IntegrationManager,
    IntegrationType,
)

Handler = Callable[[httpx.Request], httpx.Response]


def _manager(handler: Handler, config: dict | None = None) -> IntegrationManager:
    return IntegrationManager(config or {}, transport=httpx.MockTransport(handler))


def _ok_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/":
        return httpx.Response(200, json={"status": "ok"})
    if request.url.path == "/items":
        return httpx.Response(
            200,
            json={"items": [1, 2], "page": request.url.params.get("page")},
        )
    return httpx.Response(404, json={"error": "not found"})


def test_integration_type_values() -> None:
    assert IntegrationType("database") is IntegrationType.DATABASE
    assert {t.value for t in IntegrationType} == {
        "database",
        "api",
        "message_queue",
        "file_system",
        "web_service",
        "iot_device",
    }


def test_connector_defaults_and_independent_headers() -> None:
    first = APIConnector(name="a", base_url="http://a")
    second = APIConnector(name="b", base_url="http://b")
    assert first.auth_type == "none"
    assert first.timeout == 30
    assert first.headers == {}
    first.headers["X"] = "1"
    assert second.headers == {}


def test_register_and_reject_duplicate() -> None:
    manager = IntegrationManager({"k": 1})
    connector = APIConnector(name="svc", base_url="http://svc", auth_type="bearer")
    assert manager.config == {"k": 1}
    assert manager.register_api_connector(connector) is True
    assert manager.register_api_connector(APIConnector("svc", "http://other")) is False
    assert manager.connectors["svc"] is connector


def test_connect_unknown_connector() -> None:
    manager = IntegrationManager({})
    assert manager.connect_to_api("missing") is False
    assert manager.active_connections == {}


def test_connect_query_disconnect_lifecycle() -> None:
    manager = _manager(_ok_handler)
    connector = APIConnector(name="svc", base_url="http://api.test", timeout=5)
    manager.register_api_connector(connector)

    # Query before connecting fails.
    assert manager.query_api("svc", "/items") is None

    assert manager.connect_to_api("svc") is True
    connection = manager.active_connections["svc"]
    assert connection["connector"] is connector
    assert connection["status"] == "connected"
    assert connection["connected_at"] != "2024-10-27T12:00:00"
    assert connection["connected_at"].endswith("+00:00")
    assert connection["status_code"] == 200

    response = manager.query_api("svc", "/items", {"page": 2})
    assert response == {
        "endpoint": "/items",
        "params": {"page": 2},
        "response": {"items": [1, 2], "page": "2"},
        "status_code": 200,
        "status": "success",
    }
    assert manager.query_api("svc", "/x") is None  # 404 is reported, not mocked
    assert manager.query_api("svc", "/items")["params"] is None  # type: ignore[index]

    listing = manager.list_integrations()
    assert listing == {
        "connectors": {
            "svc": {
                "name": "svc",
                "base_url": "http://api.test",
                "auth_type": "none",
                "timeout": 5,
            }
        },
        "active_connections": ["svc"],
    }

    assert manager.disconnect_api("svc") is True
    assert manager.disconnect_api("svc") is False
    assert manager.list_integrations()["active_connections"] == []


def test_connect_reports_http_error_status() -> None:
    manager = _manager(lambda request: httpx.Response(401, json={"error": "nope"}))
    manager.register_api_connector(APIConnector("svc", "http://api.test"))
    assert manager.connect_to_api("svc") is False
    assert manager.active_connections == {}


def test_connect_reports_unreachable_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    manager = _manager(handler)
    manager.register_api_connector(APIConnector("svc", "http://api.test"))
    assert manager.connect_to_api("svc") is False


def test_bearer_auth_header_is_sent() -> None:
    seen: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json={"status": "ok"})

    manager = _manager(handler, {"api_keys": {"svc": "secret-token"}})
    manager.register_api_connector(
        APIConnector("svc", "http://api.test", auth_type="bearer")
    )
    assert manager.connect_to_api("svc") is True
    assert seen == ["Bearer secret-token"]


def test_missing_credentials_fail_connection() -> None:
    manager = _manager(_ok_handler)
    manager.register_api_connector(
        APIConnector("svc", "http://api.test", auth_type="bearer")
    )
    assert manager.connect_to_api("svc") is False


def test_query_timeout_and_error_are_reported() -> None:
    manager = _manager(_ok_handler)
    manager.register_api_connector(APIConnector("svc", "http://api.test"))
    assert manager.connect_to_api("svc") is True

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    manager._transport = httpx.MockTransport(timeout_handler)
    assert manager.query_api("svc", "/items") is None


def test_connect_failure_is_reported() -> None:
    class FailingStore(dict):  # type: ignore[type-arg]
        def __setitem__(self, key: Any, value: Any) -> None:
            raise RuntimeError("store unavailable")

    manager = _manager(_ok_handler)
    manager.register_api_connector(APIConnector(name="svc", base_url="http://api.test"))
    manager.active_connections = FailingStore()
    assert manager.connect_to_api("svc") is False
    assert "svc" not in manager.active_connections
