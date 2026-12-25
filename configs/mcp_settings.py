"""MCP server registrations for the agentic loop."""

import sys
from pathlib import Path

from configs.settings import settings
from packages.MCP import MCPServerConfig, StdioTransport, StreamableHTTPTransport


PROJECT_ROOT = Path("/sdcard/Acode/AI Prototypes/new_agentic_loop")


class MCPSettings:
    """Build the configured local and optional remote MCP server list."""

    @property
    def servers(self) -> list[MCPServerConfig]:
        servers: list[MCPServerConfig] = []

        # Existing optional Zapier server.
        if settings.zapier_url:
            servers.append(
                MCPServerConfig(
                    name="zapier",
                    transport=StreamableHTTPTransport(
                        url=settings.zapier_url,
                        bearer_token=settings.zapier_token or None,
                        terminate_on_close=False,
                    ),
                )
            )

        return servers


mcp_settings = MCPSettings()