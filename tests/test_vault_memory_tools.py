from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import frontmatter
import httpx
import pytest
from fastmcp import Client, Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.lifespan import lifespan

from mcps.config import ServerConfig, VaultSettings
from mcps.rag.note_paths import (
    is_malformed_reference,
    pick_note,
    select_matching,
    to_note_path,
    to_source_path,
)
from mcps.server import create_server
from mcps.tools import vault_memory

VALID_ARGS: dict[str, Any] = {
    "name": "Fact",
    "description": "A fact.",
    "content": "x",
}


class FakeContext:
    def __init__(self, lifespan_context: dict[str, object]):
        self.lifespan_context = lifespan_context


class FakeScheduler:
    async def refresh(self, timeout: object) -> bool:
        return True


class FakeSearchVault:
    """Search boundary: returns canned chunks and records the calls."""

    def __init__(self, source_paths: list[str] | None = None, fail: bool = False):
        self.source_paths = source_paths or []
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def search(
        self, query: str, tags: list[str] | None = None, path: str | None = None
    ) -> list[Any]:
        self.calls.append({"query": query, "path": path})
        if self.fail:
            raise RuntimeError("index is down")
        return [SimpleNamespace(source_path=path) for path in self.source_paths]


class FakeVault:
    """Resolution boundary: resolves references over the real files in a folder."""

    def __init__(self, root: Path):
        self.root = root

    async def resolve_source_path(self, reference: str) -> str:
        if reference.startswith("/"):
            if is_malformed_reference(reference):
                raise FileNotFoundError(f"No file found matching: {reference}")
            return to_source_path(reference)
        notes = [
            to_note_path(path.relative_to(self.root).as_posix())
            for path in self.root.rglob("*.md")
        ]
        matches = select_matching(reference, notes)
        if not matches:
            raise FileNotFoundError(f"No file found matching: {reference}")
        return to_source_path(pick_note(matches))


class FakeRecallVault:
    """Search boundary for recall: canned hits per scope path, records the calls."""

    MODIFIED_AT = 1764374400.0  # 2025-11-29 00:00 UTC

    def __init__(self, hits: dict[str, list[str]], fail: bool = False):
        self.hits = hits
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def search(
        self, query: str, tags: list[str] | None = None, path: str | None = None
    ) -> list[Any]:
        self.calls.append({"query": query, "path": path})
        if self.fail:
            raise RuntimeError("index is down")
        return [
            SimpleNamespace(
                source_path=source_path,
                description=f"About {Path(source_path).stem}",
                title=Path(source_path).stem,
                wikilink_name=Path(source_path).stem,
                modified_at=self.MODIFIED_AT,
            )
            for source_path in self.hits.get(path or "", [])
        ]


def make_context(
    vault: Path,
    memory_dir: str = "Memory",
    search_vault: FakeSearchVault | FakeVault | FakeRecallVault | None = None,
) -> Context:
    config = ServerConfig(
        vault=VaultSettings(VAULT=vault, MEMORY_DIR=memory_dir),
    )
    lifespan_context: dict[str, object] = {
        "obsidian_config": config,
        "obsidian_index_scheduler": FakeScheduler(),
    }
    if search_vault is not None:
        lifespan_context["obsidian_vault"] = search_vault
    return cast(Context, FakeContext(lifespan_context))


def make_memory_server(vault: Path) -> FastMCP:
    """Bare server with only the memory tools: no RAG lifespan, no index."""
    config = ServerConfig(vault=VaultSettings(VAULT=vault))

    @lifespan
    async def memory_lifespan(server: FastMCP):
        yield {"obsidian_config": config}

    mcp = FastMCP("memory-test", lifespan=memory_lifespan)
    vault_memory.register_tools(mcp)
    return mcp


def read_memory(vault: Path, note_path: str) -> frontmatter.Post:
    return frontmatter.load(vault / f"{note_path.removeprefix('/')}.md")


async def add(vault: Path, name: str = "Fact", **kwargs: Any) -> str:
    kwargs.setdefault("content", "A fact. More.")
    kwargs.setdefault("description", "A fact.")
    result = await vault_memory.remember(
        name=name, ctx=make_context(vault), **kwargs
    )
    return result.note_path


async def delete(vault: Path, note: str) -> str:
    ctx = make_context(vault, search_vault=FakeVault(vault))
    return (await vault_memory.forget(note, ctx)).deleted


async def recall(
    vault: Path,
    search_vault: FakeRecallVault,
    memory_dir: str = "Memory",
    **kwargs: Any,
) -> str:
    ctx = make_context(vault, memory_dir, search_vault)
    return await vault_memory.recall(ctx=ctx, **kwargs)


def write_memory_file(
    vault: Path, rel: str, description: str | None, mtime: float
) -> Path:
    """Write a note (frontmatter only when a description is given), set its mtime."""
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if description is None:
        path.write_text("Only a body.\n", encoding="utf-8")
    else:
        note = frontmatter.Post("Body.", description=description)
        path.write_text(frontmatter.dumps(note) + "\n", encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


@asynccontextmanager
async def index_client(vault: Path) -> AsyncGenerator[httpx.AsyncClient]:
    """HTTP client over the real server app; the lifespan (RAG index) is not run."""
    server = create_server(ServerConfig(vault=VaultSettings(VAULT=vault)))
    transport = httpx.ASGITransport(app=server.mcp.http_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


class TestAddMemory:
    async def test_default_project_is_general(self, tmp_path: Path):
        note_path = await add(tmp_path, "UV Lock Pitfall")

        assert note_path == "/Memory/general/UV Lock Pitfall"
        assert (tmp_path / "Memory/general/UV Lock Pitfall.md").is_file()

    async def test_project_is_the_subfolder(self, tmp_path: Path):
        note_path = await add(tmp_path, "Pin Versions", project="my-app")

        assert note_path == "/Memory/my-app/Pin Versions"
        assert (tmp_path / "Memory/my-app/Pin Versions.md").is_file()

    async def test_unicode_names_are_kept(self, tmp_path: Path):
        note_path = await add(tmp_path, "Мой факт", project="Проект")

        assert note_path == "/Memory/Проект/Мой факт"

    async def test_custom_memory_dir(self, tmp_path: Path):
        result = await vault_memory.remember(
            name="T",
            description="d",
            content="x",
            ctx=make_context(tmp_path, memory_dir="Agent/Notes"),
        )

        assert result.note_path == "/Agent/Notes/general/T"
        assert (tmp_path / "Agent/Notes/general/T.md").is_file()

    async def test_frontmatter_and_body(self, tmp_path: Path):
        note_path = await add(
            tmp_path,
            "T",
            project="p",
            description="  Short \n summary ",
            content="\nThe fact.\n",
        )

        post = read_memory(tmp_path, note_path)
        assert post["description"] == "Short summary"
        assert post["project"] == "p"
        assert post["source"] == "agent"
        assert isinstance(
            datetime.fromisoformat(str(post["created"])), datetime
        )
        assert post.content == "The fact."

    async def test_name_and_project_whitespace_is_collapsed(self, tmp_path: Path):
        note_path = await add(tmp_path, "  A \n B ", project=" My   App ")

        assert note_path == "/Memory/My App/A B"

    @pytest.mark.parametrize(
        "name",
        ["", "   ", "a/b", "/a", "a\\b", ".", "..", "x.md", "a#b", "a|b", "[a]", "a^b"],
    )
    async def test_unusable_name_is_rejected(self, tmp_path: Path, name: str):
        with pytest.raises(ToolError, match="name"):
            await add(tmp_path, name)

        assert not (tmp_path / "Memory").exists()

    @pytest.mark.parametrize(
        "project",
        ["", "a/b", "../x", "..", "a\\b", "x.md"],
    )
    async def test_unusable_project_is_rejected(self, tmp_path: Path, project: str):
        with pytest.raises(ToolError, match="project"):
            await add(tmp_path, project=project)

        assert not (tmp_path / "Memory").exists()

    async def test_blank_content_is_rejected(self, tmp_path: Path):
        with pytest.raises(ToolError, match="content"):
            await add(tmp_path, "T", content="  \n ")

        assert not (tmp_path / "Memory").exists()

    async def test_existing_note_is_never_overwritten(self, tmp_path: Path):
        first = await add(tmp_path, "T", content="first")

        with pytest.raises(ToolError, match=first):
            await add(tmp_path, "T", content="second")

        assert read_memory(tmp_path, first).content == "first"

    async def test_unusable_memory_folder_is_not_reported_as_existing_note(
        self, tmp_path: Path
    ):
        (tmp_path / "Memory").write_text("a file, not a folder")

        with pytest.raises(ToolError) as error:
            await add(tmp_path, "T")

        assert "already exists" not in str(error.value)

    async def test_project_folder_symlinked_outside_memory_is_rejected(
        self, tmp_path: Path
    ):
        vault = tmp_path / "vault"
        outside = tmp_path / "outside"
        outside.mkdir()
        (vault / "Memory").mkdir(parents=True)
        (vault / "Memory/escape").symlink_to(outside, target_is_directory=True)

        with pytest.raises(ToolError, match="memory folder"):
            await add(vault, "T", project="escape")

        assert list(outside.iterdir()) == []

    async def test_project_folder_symlinked_inside_memory_is_accepted(
        self, tmp_path: Path
    ):
        (tmp_path / "Memory/real").mkdir(parents=True)
        (tmp_path / "Memory/alias").symlink_to(
            tmp_path / "Memory/real", target_is_directory=True
        )

        note_path = await add(tmp_path, "T", project="alias")

        assert note_path == "/Memory/alias/T"
        assert (tmp_path / "Memory/real/T.md").is_file()


class TestAddMemoryResult:
    async def test_result_holds_only_the_note_path(self, tmp_path: Path):
        result = await vault_memory.remember(
            name="T",
            description="d",
            content="x",
            ctx=make_context(tmp_path, search_vault=FakeSearchVault(["Memory/a.md"])),
        )

        assert result.model_dump() == {"note_path": "/Memory/general/T"}


class TestDeleteMemory:
    @pytest.mark.parametrize(
        "reference",
        ["/Memory/my-app/X", "my-app/X", "X"],
    )
    async def test_deletes_note_by_full_partial_or_bare_reference(
        self, tmp_path: Path, reference: str
    ):
        note_path = await add(tmp_path, "X", project="my-app")

        deleted = await delete(tmp_path, reference)

        assert deleted == note_path
        assert not (tmp_path / "Memory/my-app").exists()
        assert (tmp_path / "Memory").is_dir()

    async def test_keeps_folder_with_sibling_note(self, tmp_path: Path):
        first = await add(tmp_path, "A", project="p")
        await add(tmp_path, "B", project="p")

        await delete(tmp_path, first)

        assert not (tmp_path / "Memory/p/A.md").exists()
        assert (tmp_path / "Memory/p/B.md").is_file()

    async def test_refreshes_the_index_before_resolving(self, tmp_path: Path):
        events: list[str] = []
        note_path = await add(tmp_path, "X")

        class RecordingScheduler(FakeScheduler):
            async def refresh(self, timeout: object) -> bool:
                events.append("refresh")
                return True

        class RecordingVault(FakeVault):
            async def resolve_source_path(self, reference: str) -> str:
                events.append("resolve")
                return await super().resolve_source_path(reference)

        ctx = make_context(tmp_path, search_vault=RecordingVault(tmp_path))
        cast(FakeContext, ctx).lifespan_context["obsidian_index_scheduler"] = (
            RecordingScheduler()
        )

        await vault_memory.forget(note_path, ctx)

        assert events == ["refresh", "resolve"]

    @pytest.mark.parametrize(
        ("reference", "reason"),
        [
            ("/Notes/Other", "memory folder"),
            ("Other", "memory folder"),
            ("/Memory", "memory folder"),
            ("/Memory/../Notes/Other", "No file found"),
            ("/Memory/general/x.md", "No file found"),
            ("/Memory/general", "No file found"),
            ("/Memory/general/missing", "No file found"),
            ("Missing", "No file found"),
        ],
    )
    async def test_invalid_references_are_rejected(
        self, tmp_path: Path, reference: str, reason: str
    ):
        (tmp_path / "Notes").mkdir()
        (tmp_path / "Notes/Other.md").write_text("keep")
        kept = await add(tmp_path, "x")

        with pytest.raises(ToolError, match=reason):
            await delete(tmp_path, reference)

        assert (tmp_path / "Notes/Other.md").read_text() == "keep"
        assert (tmp_path / f"{kept.removeprefix('/')}.md").is_file()
        assert await delete(tmp_path, kept) == kept

    async def test_symlinked_note_pointing_outside_memory_is_rejected(
        self, tmp_path: Path
    ):
        outside = tmp_path / "outside.md"
        outside.write_text("keep")
        vault = tmp_path / "vault"
        (vault / "Memory/general").mkdir(parents=True)
        (vault / "Memory/general/link.md").symlink_to(outside)

        with pytest.raises(ToolError, match="memory folder"):
            await delete(vault, "/Memory/general/link")

        assert outside.read_text() == "keep"


class TestRegistration:
    async def test_tools_are_registered_with_annotations(self, tmp_path: Path):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=tmp_path)))

        tools = {tool.name: tool for tool in await server.mcp.list_tools()}

        assert "update_memory" not in tools
        add_tool = tools["remember"]
        delete_tool = tools["forget"]
        assert add_tool.annotations is not None
        assert add_tool.annotations.read_only_hint is False
        assert add_tool.annotations.destructive_hint is False
        assert delete_tool.annotations is not None
        assert delete_tool.annotations.read_only_hint is False
        assert delete_tool.annotations.destructive_hint is True

    async def test_remember_takes_only_four_arguments(self, tmp_path: Path):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=tmp_path)))

        tools = {tool.name: tool for tool in await server.mcp.list_tools()}

        schema = tools["remember"].parameters
        assert set(schema["properties"]) == {
            "name",
            "description",
            "project",
            "content",
        }
        assert set(schema["required"]) == {"name", "description", "content"}
        assert schema["properties"]["project"]["default"] == "general"

    async def test_forget_takes_a_note_reference(self, tmp_path: Path):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=tmp_path)))

        tools = {tool.name: tool for tool in await server.mcp.list_tools()}

        schema = tools["forget"].parameters
        assert set(schema["properties"]) == {"note"}
        assert "partial path" in schema["properties"]["note"]["description"]

    async def test_tools_are_absent_without_vault(self):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=None)))

        names = {tool.name for tool in await server.mcp.list_tools()}

        assert {
            "remember",
            "update_memory",
            "forget",
            "recall",
        }.isdisjoint(names)

    async def test_memory_tools_are_always_loaded(self, tmp_path: Path):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=tmp_path)))

        tools = await server.mcp.list_tools()

        always_loaded = {
            tool.name
            for tool in tools
            if (tool.meta or {}).get("anthropic/alwaysLoad") is True
        }
        assert always_loaded == {"recall", "remember", "forget"}

    async def test_recall_is_read_only(self, tmp_path: Path):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=tmp_path)))

        tools = {tool.name: tool for tool in await server.mcp.list_tools()}

        recall_tool = tools["recall"]
        assert recall_tool.annotations is not None
        assert recall_tool.annotations.read_only_hint is True
        schema = recall_tool.parameters
        assert set(schema["properties"]) == {"query", "project", "limit"}
        assert schema["required"] == ["query"]
        assert schema["properties"]["project"]["default"] == "general"
        assert schema["properties"]["limit"]["default"] == 6

    @pytest.mark.parametrize(
        ("tool_name", "phrases"),
        [
            ("recall", ["before"]),
            ("remember", ["preference", "correct"]),
            ("forget", ["forget"]),
        ],
    )
    async def test_memory_descriptions_name_triggers_and_fit_limit(
        self, tmp_path: Path, tool_name: str, phrases: list[str]
    ):
        server = create_server(ServerConfig(vault=VaultSettings(VAULT=tmp_path)))

        tools = {tool.name: tool for tool in await server.mcp.list_tools()}

        description = tools[tool_name].description
        assert description is not None
        assert len(description) < 4096
        for phrase in phrases:
            assert phrase in description


class TestSchemaValidation:
    async def test_valid_call_writes_note(self, tmp_path: Path):
        async with Client(make_memory_server(tmp_path)) as client:
            result = await client.call_tool("remember", VALID_ARGS)

        assert result.structured_content is not None
        assert result.structured_content["note_path"] == "/Memory/general/Fact"

    @pytest.mark.parametrize(
        "arguments",
        [
            {**VALID_ARGS, "content": ""},
            {
                **VALID_ARGS,
                "content": "x" * (vault_memory.MAX_CONTENT_LENGTH + 1),
            },
            {**VALID_ARGS, "name": ""},
            {**VALID_ARGS, "name": "n" * 121},
            {**VALID_ARGS, "description": "d" * 201},
            {**VALID_ARGS, "project": "p" * 101},
            {"name": "Fact", "content": "x"},
            {"description": "d", "content": "x"},
            {**VALID_ARGS, "kind": "reference"},
        ],
    )
    async def test_out_of_limit_arguments_are_rejected(
        self, tmp_path: Path, arguments: dict[str, Any]
    ):
        async with Client(make_memory_server(tmp_path)) as client:
            with pytest.raises(ToolError):
                await client.call_tool("remember", arguments)

        assert not (tmp_path / "Memory").exists()

    @pytest.mark.parametrize(
        "arguments",
        [
            {"query": ""},
            {"query": "q", "limit": 0},
            {"query": "q", "limit": 21},
        ],
    )
    async def test_recall_arguments_out_of_bounds_are_rejected(
        self, tmp_path: Path, arguments: dict[str, Any]
    ):
        async with Client(make_memory_server(tmp_path)) as client:
            with pytest.raises(ToolError, match="validation error"):
                await client.call_tool("recall", arguments)


NOTE_DATE = date(2025, 11, 29)


def cap_entries() -> list[vault_memory.MemoryEntry]:
    """30 entries whose lines are 187 chars each (see the cap fixture math)."""
    return [
        vault_memory.MemoryEntry(f"/Memory/general/N{i:02d}", "d" * 150, NOTE_DATE)
        for i in range(30)
    ]


def cap_line(index: int) -> str:
    return f"- [2025-11-29] (/Memory/general/N{index:02d}) {'d' * 150}"


class TestFormatMemoryLines:
    def test_formats_date_path_and_description(self):
        entries = [
            vault_memory.MemoryEntry("/Memory/general/A", "Uses uv", NOTE_DATE)
        ]

        result = vault_memory.format_memory_lines(entries)

        assert result == "- [2025-11-29] (/Memory/general/A) Uses uv"

    def test_empty_input_gives_empty_text(self):
        assert vault_memory.format_memory_lines([]) == ""

    def test_cap_drops_tail_and_reports_count(self):
        result = vault_memory.format_memory_lines(cap_entries())

        lines = result.splitlines()
        assert len(lines) == 11
        assert lines[:10] == [cap_line(i) for i in range(10)]
        assert lines[10] == "- (20 more not shown; use recall)"
        assert len(result) <= 2_000

    def test_marker_alone_when_first_line_does_not_fit(self):
        entries = cap_entries()

        with_marker = vault_memory.format_memory_lines(entries, max_chars=100)
        without_room = vault_memory.format_memory_lines(entries, max_chars=10)

        assert with_marker == "- (30 more not shown; use recall)"
        assert without_room == ""


class TestRecallMemory:
    async def test_project_hits_come_before_general(self, tmp_path: Path):
        search = FakeRecallVault(
            {
                "Memory/app/": ["Memory/app/P.md"],
                "Memory/general/": ["Memory/general/G.md"],
            }
        )

        result = await recall(tmp_path, search, query="q", project="app")

        lines = result.splitlines()
        assert len(lines) == 2
        assert "(/Memory/app/P)" in lines[0]
        assert "(/Memory/general/G)" in lines[1]
        assert {call["path"] for call in search.calls} == {
            "Memory/app/",
            "Memory/general/",
        }

    async def test_general_project_searches_once(self, tmp_path: Path):
        search = FakeRecallVault({"Memory/general/": ["Memory/general/G.md"]})

        await recall(tmp_path, search, query="q")

        assert [call["path"] for call in search.calls] == ["Memory/general/"]

    async def test_duplicate_chunks_of_one_note_appear_once(self, tmp_path: Path):
        search = FakeRecallVault(
            {"Memory/general/": ["Memory/general/G.md", "Memory/general/G.md"]}
        )

        result = await recall(tmp_path, search, query="q")

        assert len(result.splitlines()) == 1
        assert "/Memory/general/G" in result

    async def test_limit_caps_distinct_notes(self, tmp_path: Path):
        search = FakeRecallVault(
            {
                "Memory/app/": [f"Memory/app/P{i}.md" for i in range(5)],
                "Memory/general/": [f"Memory/general/G{i}.md" for i in range(5)],
            }
        )

        result = await recall(tmp_path, search, query="q", project="app", limit=3)

        lines = result.splitlines()
        assert len(lines) == 3
        assert all("(/Memory/app/" in line for line in lines)

    async def test_wildcard_project_does_not_leak_other_projects(
        self, tmp_path: Path
    ):
        search = FakeRecallVault(
            {"Memory/team_a/": ["Memory/team_a/A.md", "Memory/teamXa/B.md"]}
        )

        result = await recall(tmp_path, search, query="q", project="team_a")

        assert "/Memory/team_a/A" in result
        assert "teamXa" not in result

    async def test_line_uses_description_and_modified_date(self, tmp_path: Path):
        search = FakeRecallVault({"Memory/general/": ["Memory/general/G.md"]})

        result = await recall(tmp_path, search, query="q")

        assert result == "- [2025-11-29] (/Memory/general/G) About G"

    async def test_no_hits_returns_no_memories_text(self, tmp_path: Path):
        result = await recall(tmp_path, FakeRecallVault({}), query="q")

        assert result == "No memories found."

    @pytest.mark.parametrize("project", ["a/b", "..", "   "])
    async def test_unusable_project_is_rejected(self, tmp_path: Path, project: str):
        search = FakeRecallVault({})

        with pytest.raises(ToolError):
            await recall(tmp_path, search, query="q", project=project)

        assert search.calls == []

    async def test_search_failure_is_a_tool_error(self, tmp_path: Path):
        search = FakeRecallVault({}, fail=True)

        with pytest.raises(ToolError, match=r"^Memory search failed"):
            await recall(tmp_path, search, query="q")

    async def test_custom_memory_dir_scopes_search(self, tmp_path: Path):
        search = FakeRecallVault({})

        await recall(tmp_path, search, memory_dir="Notes/Mem", query="q")

        assert [call["path"] for call in search.calls] == ["Notes/Mem/general/"]

    async def test_memory_dir_slashes_do_not_reach_the_search_scope(
        self, tmp_path: Path
    ):
        search = FakeRecallVault({})

        await recall(tmp_path, search, memory_dir="Notes/Mem/", query="q")

        assert [call["path"] for call in search.calls] == ["Notes/Mem/general/"]


OLD =1764288000.0  # 2025-11-28 00:00 UTC
NEW = 1764374400.0  # 2025-11-29 00:00 UTC
NOON = 1764417600.0  # 2025-11-29 12:00 UTC

GENERAL_LINE = "- [2025-11-28] (/Memory/general/G) general fact"


def write_index_fixture(vault: Path) -> None:
    write_memory_file(vault, "Memory/app/Old.md", "old fact", OLD)
    write_memory_file(vault, "Memory/app/New.md", "new fact", NEW)
    write_memory_file(vault, "Memory/general/G.md", "general fact", OLD)


class TestMemoryIndexRoute:
    async def test_lists_project_newest_first_then_general(self, tmp_path: Path):
        write_index_fixture(tmp_path)

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index", params={"project": "app"})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        assert response.text.splitlines() == [
            "- [2025-11-29] (/Memory/app/New) new fact",
            "- [2025-11-28] (/Memory/app/Old) old fact",
            GENERAL_LINE,
        ]

    async def test_without_project_lists_general_only(self, tmp_path: Path):
        write_index_fixture(tmp_path)

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index")

        assert response.status_code == 200
        assert response.text.splitlines() == [GENERAL_LINE]

    async def test_general_project_is_listed_once(self, tmp_path: Path):
        write_index_fixture(tmp_path)

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index", params={"project": "general"})

        assert response.text.splitlines() == [GENERAL_LINE]

    async def test_missing_folders_return_empty_body(self, tmp_path: Path):
        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index", params={"project": "app"})

        assert response.status_code == 200
        assert response.text == ""

    @pytest.mark.parametrize(
        "project", ["a/b", "..", "p" * (vault_memory.MAX_PROJECT_LENGTH + 1)]
    )
    async def test_unusable_project_returns_400(self, tmp_path: Path, project: str):
        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index", params={"project": project})

        assert response.status_code == 400

    async def test_blank_project_lists_general_only(self, tmp_path: Path):
        write_index_fixture(tmp_path)

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index", params={"project": "  "})

        assert response.status_code == 200
        assert response.text.splitlines() == [GENERAL_LINE]

    async def test_missing_description_falls_back_to_file_stem(
        self, tmp_path: Path
    ):
        write_memory_file(tmp_path, "Memory/general/Plain.md", None, NEW)

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index")

        assert response.text == "- [2025-11-29] (/Memory/general/Plain) Plain"

    async def test_symlink_leaving_memory_root_is_skipped(self, tmp_path: Path):
        outside = write_memory_file(tmp_path, "outside.md", "leaked", NEW)
        write_memory_file(tmp_path, "Memory/general/G.md", "general fact", OLD)
        (tmp_path / "Memory/general/Out.md").symlink_to(outside)

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index")

        assert response.text == GENERAL_LINE

    async def test_long_index_is_capped(self, tmp_path: Path):
        for index in range(30):
            write_memory_file(
                tmp_path, f"Memory/general/N{index:02d}.md", "d" * 150, NOON - index
            )
        marker = "- (20 more not shown; use recall)"
        expected = "\n".join([*(cap_line(i) for i in range(10)), marker])

        async with index_client(tmp_path) as client:
            response = await client.get("/memory/index")

        assert response.text == expected
