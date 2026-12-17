from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastmcp import FastMCP
from fastmcp.server.lifespan import lifespan

from mcps.config import ServerConfig, VaultSettings
from mcps.server import create_server


@asynccontextmanager
async def http_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROJECT", "server-project")
    config = ServerConfig(vault=VaultSettings(VAULT=tmp_path))

    @lifespan
    async def memory_only(server: FastMCP):
        yield {"obsidian_config": config}

    monkeypatch.setattr("mcps.server.build_research_lifespan", lambda _: memory_only)
    monkeypatch.setattr(
        "mcps.server.obsidian_vault.build_obsidian_lifespan", lambda _: memory_only
    )
    app = create_server(config).mcp.http_app(stateless_http=True, json_response=True)
    async with (
        app.lifespan(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Accept": "application/json, text/event-stream"},
        ) as client,
    ):
        yield client


async def rpc(client, method, headers, **params):
    response = await client.post(
        "/mcp",
        headers=headers,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
    )
    response.raise_for_status()
    return response.json()["result"]


async def test_tool_lists_are_request_local(tmp_path, monkeypatch):
    async with http_client(tmp_path, monkeypatch) as client:
        headers = {"X-Project-Name": "client-project", "X-Disable-Web-Research": "True"}
        for request_headers, project, enabled in [
            (headers, "client-project", False),
            ({}, "server-project", True),
        ]:
            result = await rpc(client, "tools/list", request_headers)
            tools = {tool["name"]: tool for tool in result["tools"]}
            for name in ("web_research", "web_research_status"):
                assert (name in tools) is enabled
            for name in ("remember", "recall"):
                assert project in tools[name]["description"]
                schema = tools[name]["inputSchema"]
                assert schema["properties"]["project"]["default"] == project


async def test_project_precedence_on_write_and_index(tmp_path, monkeypatch):
    async with http_client(tmp_path, monkeypatch) as client:
        headers = {"x-project-name": "client-project"}
        for request_headers, overrides, project in [
            ({}, {}, "server-project"),
            (headers, {}, "client-project"),
            (headers, {"project": "explicit"}, "explicit"),
        ]:
            args = {
                "name": "Fact",
                "description": "A fact",
                "content": "x",
                **overrides,
            }
            result = await rpc(
                client, "tools/call", request_headers, name="remember", arguments=args
            )
            path = f"/Memory/{project}/Fact"
            assert result["structuredContent"]["note_path"] == path
            response = await client.get(
                "/memory/index", headers=request_headers, params=overrides
            )
            assert path in response.text


async def test_header_cannot_enable_server_disabled_research(tmp_path, monkeypatch):
    monkeypatch.setenv("DISABLE_WEB_RESEARCH", "true")
    async with http_client(tmp_path, monkeypatch) as client:
        result = await rpc(client, "tools/list", {"x-disable-web-research": "false"})
        assert "web_research" not in {tool["name"] for tool in result["tools"]}


async def test_disable_web_research_without_http(monkeypatch):
    monkeypatch.setenv("DISABLE_WEB_RESEARCH", "true")
    server = create_server(ServerConfig())
    assert not any(
        tool.name.startswith("web_research") for tool in await server.mcp.list_tools()
    )
