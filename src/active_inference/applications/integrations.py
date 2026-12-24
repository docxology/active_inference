"""
Application Framework - Integration Tools

APIs and connectors for integrating Active Inference applications with external
systems, databases, and services. Provides standardized interfaces for common
integration patterns and external system connectivity.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


class IntegrationType(Enum):
    """Types of external integrations"""

    DATABASE = "database"
    API = "api"
    MESSAGE_QUEUE = "message_queue"
    FILE_SYSTEM = "file_system"
    WEB_SERVICE = "web_service"
    IOT_DEVICE = "iot_device"


@dataclass
class APIConnector:
    """API connector configuration"""

    name: str
    base_url: str
    auth_type: str = "none"  # none, basic, bearer, api_key
    headers: Dict[str, str] = field(default_factory=dict)
    timeout: int = 30

    def __post_init__(self) -> None:
        if not self.headers:
            self.headers = {}


class IntegrationManager:
    """Manages integrations with external systems"""

    def __init__(
        self,
        config: Dict[str, Any],
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.config = config
        self.connectors: Dict[str, APIConnector] = {}
        self.active_connections: Dict[str, Any] = {}
        self._transport = transport

        logger.info("IntegrationManager initialized")

    def register_api_connector(self, connector: APIConnector) -> bool:
        """Register a new API connector"""
        if connector.name in self.connectors:
            logger.warning(f"Connector {connector.name} already registered")
            return False

        self.connectors[connector.name] = connector
        logger.info(f"Registered API connector: {connector.name}")
        return True

    def _auth_config(
        self, connector: APIConnector
    ) -> Tuple[Dict[str, str], Optional[Tuple[str, str]]]:
        """Resolve request headers and basic-auth credentials for a connector."""
        headers = dict(connector.headers)
        if connector.auth_type == "none":
            return headers, None

        api_keys = self.config.get("api_keys", {})
        if connector.auth_type == "bearer":
            token = api_keys.get(connector.name)
            if not token:
                raise ValueError(
                    f"Missing bearer token for connector '{connector.name}'"
                )
            headers["Authorization"] = f"Bearer {token}"
            return headers, None

        if connector.auth_type == "api_key":
            key = api_keys.get(connector.name)
            if not key:
                raise ValueError(f"Missing API key for connector '{connector.name}'")
            headers["X-API-Key"] = key
            return headers, None

        if connector.auth_type == "basic":
            credentials = self.config.get("credentials", {}).get(connector.name)
            if not credentials:
                raise ValueError(
                    f"Missing basic-auth credentials for connector '{connector.name}'"
                )
            return headers, (credentials[0], credentials[1])

        raise ValueError(f"Unsupported auth_type '{connector.auth_type}'")

    def _client(self, connector: APIConnector) -> httpx.Client:
        """Build an ``httpx`` client for a connector."""
        headers, auth = self._auth_config(connector)
        return httpx.Client(
            base_url=connector.base_url,
            headers=headers,
            auth=auth,
            timeout=connector.timeout,
            transport=self._transport,
        )

    def connect_to_api(self, connector_name: str) -> bool:
        """Establish a connection to an API by probing its base URL."""
        if connector_name not in self.connectors:
            logger.error(f"Connector {connector_name} not found")
            return False

        connector = self.connectors[connector_name]

        try:
            logger.info(f"Connecting to API: {connector.base_url}")
            with self._client(connector) as client:
                response = client.get("/")

            if response.status_code >= 400:
                logger.error(
                    f"Failed to connect to {connector_name}: "
                    f"HTTP {response.status_code}"
                )
                return False

            self.active_connections[connector_name] = {
                "connector": connector,
                "status": "connected",
                "connected_at": datetime.now(timezone.utc).isoformat(),
                "status_code": response.status_code,
            }
            return True

        except Exception as e:
            logger.error(f"Failed to connect to {connector_name}: {e}")
            return False

    def query_api(
        self,
        connector_name: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Query an API endpoint and return the decoded response body."""
        if connector_name not in self.active_connections:
            logger.error(f"No active connection to {connector_name}")
            return None
        if connector_name not in self.connectors:
            logger.error(f"Connector {connector_name} not found")
            return None

        connector = self.connectors[connector_name]
        logger.info(f"Querying {connector_name}: {endpoint}")

        try:
            with self._client(connector) as client:
                response = client.get(endpoint, params=params)
        except Exception as e:
            logger.error(f"Query to {connector_name}{endpoint} failed: {e}")
            return None

        if response.status_code >= 400:
            logger.error(
                f"Query to {connector_name}{endpoint} failed: "
                f"HTTP {response.status_code}"
            )
            return None

        try:
            body: Any = response.json()
        except ValueError:
            body = response.text

        return {
            "endpoint": endpoint,
            "params": params,
            "response": body,
            "status_code": response.status_code,
            "status": "success",
        }

    def disconnect_api(self, connector_name: str) -> bool:
        """Disconnect from an API"""
        if connector_name not in self.active_connections:
            logger.warning(f"No active connection to {connector_name}")
            return False

        del self.active_connections[connector_name]
        logger.info(f"Disconnected from {connector_name}")
        return True

    def list_integrations(self) -> Dict[str, Any]:
        """List all available integrations"""
        return {
            "connectors": {
                name: {
                    "name": conn.name,
                    "base_url": conn.base_url,
                    "auth_type": conn.auth_type,
                    "timeout": conn.timeout,
                }
                for name, conn in self.connectors.items()
            },
            "active_connections": list(self.active_connections.keys()),
        }
