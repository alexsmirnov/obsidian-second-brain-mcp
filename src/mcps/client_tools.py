"""Request-local MCP discovery and memory defaults."""

import json
from collections.abc import Sequence
from copy import deepcopy

import mcp_types as mt
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.server.middleware.middleware import CallNext
from fastmcp.tools import Tool, ToolResult

from mcps.config import ClientSettings

_MEMORY_TOOLS = {"remember", "recall"}
_RESEARCH_TOOLS = {"web_research", "web_research_status"}


def _with_project(tool: Tool, project: str) -> Tool:
    # FastMCP shares registered tools across requests, including nested schemas.
    parameters = deepcopy(tool.parameters)
    parameters["properties"]["project"]["default"] = project
    quoted_project = json.dumps(project, ensure_ascii=False)
    description = f"{tool.description} Default project: {quoted_project}."
    return tool.model_copy(
        update={"parameters": parameters, "description": description}
    )


class ClientTools(Middleware):
    def __init__(self, settings: ClientSettings) -> None:
        self.settings = settings

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        headers = get_http_headers()
        project = self.settings.default_project(headers.get("x-project-name"))
        disabled = self.settings.disable_web_research or (
            headers.get("x-disable-web-research", "").strip().lower() == "true"
        )
        return [
            _with_project(tool, project) if tool.name in _MEMORY_TOOLS else tool
            for tool in await call_next(context)
            if not (disabled and tool.name in _RESEARCH_TOOLS)
        ]

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        message = context.message
        arguments = message.arguments or {}
        if message.name in _MEMORY_TOOLS and "project" not in arguments:
            project = self.settings.default_project(
                get_http_headers().get("x-project-name")
            )
            message = message.model_copy(
                update={"arguments": {**arguments, "project": project}}
            )
            context = context.copy(message=message)
        return await call_next(context)
