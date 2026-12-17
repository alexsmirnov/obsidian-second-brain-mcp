"""Agent memory tools: markdown notes stored under the vault's memory folder.

Memories are plain vault notes, so the existing search, read and traversal
tools retrieve them. The indexer picks up new and deleted files on its own.
"""

import asyncio
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any

import frontmatter
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from mcps.config import DEFAULT_PROJECT, ServerConfig
from mcps.rag.interfaces import Chunk
from mcps.rag.note_paths import is_malformed_reference
from mcps.tools.obsidian_vault import (
    NoteReference,
    vault_from_context,
    wait_for_fresh_index,
)

MAX_NAME_LENGTH = 120
MAX_DESCRIPTION_LENGTH = 200
MAX_PROJECT_LENGTH = 100
MAX_CONTENT_LENGTH = 4_000
MAX_RECALL_CHARS = 2_000
MAX_RECALL_LIMIT = 20
DEFAULT_RECALL_LIMIT = 6
MAX_QUERY_LENGTH = 500
ALWAYS_LOAD_META = {"anthropic/alwaysLoad": True}
NO_MEMORIES = "No memories found."

NameArg = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_NAME_LENGTH,
        description=(
            "Note name; it becomes the file name, so it cannot contain '/'. "
            "Make it short and specific."
        ),
    ),
]
DescriptionArg = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_DESCRIPTION_LENGTH,
        description="One-line summary used to decide relevance in search.",
    ),
]
ProjectArg = Annotated[
    str,
    Field(
        max_length=MAX_PROJECT_LENGTH,
        description=(
            "Project or repository name; it becomes the memory subfolder. "
            "Use 'general' for knowledge that holds across projects."
        ),
    ),
]
ContentArg = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_CONTENT_LENGTH,
        description=(
            "One fact, decision or lesson to remember. Write it so a reader "
            "who has not seen this session understands it. One fact per "
            "memory: split longer knowledge into several memories and link "
            "them with [[note]]."
        ),
    ),
]


QueryArg = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description=(
            "What to look for in memory: a topic, preference or question, "
            "in a few words."
        ),
    ),
]
LimitArg = Annotated[
    int,
    Field(
        ge=1,
        le=MAX_RECALL_LIMIT,
        description="Maximum number of distinct memories to return.",
    ),
]


@dataclass(frozen=True)
class MemoryEntry:
    note_path: str
    description: str
    modified: date


class AddMemoryResult(BaseModel):
    note_path: str = Field(
        description="Vault path of the new note; pass it to obsidian_read_note."
    )


class DeleteMemoryResult(BaseModel):
    deleted: str = Field(description="Vault path of the deleted note.")


_WIKILINK_BREAKERS = frozenset("#|[]^")


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _path_segment(value: str, label: str) -> str:
    """Return value as a single safe file or folder name."""
    segment = _collapse_whitespace(value)
    if (
        not segment
        or "/" in segment
        or _WIKILINK_BREAKERS.intersection(segment)
        or is_malformed_reference(segment)
    ):
        raise ToolError(f"{label} is not a usable file name: {value!r}")
    return segment


def _vault_and_memory_dir(ctx: Context) -> tuple[Path, str]:
    config: ServerConfig = ctx.lifespan_context["obsidian_config"]
    if config.vault.dir is None:
        raise ToolError("No vault is configured")
    return config.vault.dir, config.vault.memory_dir


def _ensure_in_memory_folder(memory_root: Path, target: Path) -> None:
    """Refuse a target that, after following symlinks, leaves the memory folder."""
    if not target.resolve().is_relative_to(memory_root.resolve()):
        raise ToolError(f"Not a note under the memory folder: {target.name}")


def _note_path_of(vault: Path, target: Path) -> str:
    return "/" + target.relative_to(vault).with_suffix("").as_posix()


def _render(description: str, project: str, content: str) -> str:
    metadata: dict[str, Any] = {
        "description": _collapse_whitespace(description),
        "project": project,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "agent",
        "tags": ["generated","memory"]
    }
    post = frontmatter.Post(content.strip(), **metadata)
    return frontmatter.dumps(post) + "\n"


def _write_memory(
    vault: Path,
    memory_dir: str,
    name: str,
    description: str,
    project: str,
    content: str,
) -> str:
    if not content.strip():
        raise ToolError("content is empty")
    file_name = _path_segment(name, "name")
    folder_name = _path_segment(project, "project")
    memory_root = vault / memory_dir
    folder = memory_root / folder_name
    target = folder / f"{file_name}.md"
    _ensure_in_memory_folder(memory_root, target)

    note = _render(description, folder_name, content)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ToolError(f"Could not create folder: {error.strerror or error}") from None
    try:
        with target.open("x", encoding="utf-8") as file:
            try:
                file.write(note)
            except OSError:
                target.unlink(missing_ok=True)
                raise
    except FileExistsError:
        raise ToolError(
            f"A memory already exists at {_note_path_of(vault, target)}. Read it, "
            "delete it first, or choose another name."
        ) from None
    except OSError as error:
        raise ToolError(f"Could not write memory: {error.strerror or error}") from None
    return _note_path_of(vault, target)


def _remove_memory(vault: Path, memory_dir: str, source_path: str) -> str:
    memory_root = vault / memory_dir
    target = vault / source_path
    _ensure_in_memory_folder(memory_root, target)
    if not target.is_file():
        raise ToolError(f"No file found matching: {_note_path_of(vault, target)}")
    try:
        target.unlink()
    except OSError as error:
        raise ToolError(f"Could not delete memory: {error.strerror or error}") from None
    for parent in target.parents:
        if parent == memory_root:
            break
        try:
            parent.rmdir()
        except OSError:
            break
    return _note_path_of(vault, target)


async def remember(
    name: NameArg,
    description: DescriptionArg,
    content: ContentArg,
    ctx: Context,
    project: ProjectArg = DEFAULT_PROJECT,
) -> AddMemoryResult:
    vault, memory_dir = _vault_and_memory_dir(ctx)
    note_path = await asyncio.to_thread(
        _write_memory, vault, memory_dir, name, description, project, content
    )
    return AddMemoryResult(note_path=note_path)


async def forget(note: NoteReference, ctx: Context) -> DeleteMemoryResult:
    vault, memory_dir = _vault_and_memory_dir(ctx)
    await wait_for_fresh_index(ctx)
    try:
        source_path = await vault_from_context(ctx).resolve_source_path(note)
    except FileNotFoundError as error:
        raise ToolError(str(error)) from None
    deleted = await asyncio.to_thread(_remove_memory, vault, memory_dir, source_path)
    return DeleteMemoryResult(deleted=deleted)


def _format_line(entry: MemoryEntry) -> str:
    return f"- [{entry.modified.isoformat()}] ({entry.note_path}) {entry.description}"


def _omitted_marker(count: int) -> str:
    return f"- ({count} more not shown; use recall)"


def format_memory_lines(
    entries: list[MemoryEntry], max_chars: int = MAX_RECALL_CHARS
) -> str:
    """One line per entry, cut at max_chars with a marker counting the rest."""
    shown: list[str] = []
    length = 0
    for index, entry in enumerate(entries):
        line = _format_line(entry)
        new_length = length + len(line) + (1 if shown else 0)
        remaining = len(entries) - index - 1
        marker_room = len(_omitted_marker(remaining)) + 1 if remaining else 0
        if new_length + marker_room > max_chars:
            break
        shown.append(line)
        length = new_length
    omitted = len(entries) - len(shown)
    if not omitted:
        return "\n".join(shown)
    marker = _omitted_marker(omitted)
    if not shown:
        return marker if len(marker) <= max_chars else ""
    return "\n".join([*shown, marker])


def _chunk_to_entry(chunk: Chunk) -> MemoryEntry:
    return MemoryEntry(
        note_path="/" + chunk.source_path.removesuffix(".md"),
        description=_collapse_whitespace(
            chunk.description or chunk.title or chunk.wikilink_name
        ),
        modified=datetime.fromtimestamp(chunk.modified_at, UTC).date(),
    )


def _distinct_entries(
    scopes: list[str], results: list[list[Chunk]], limit: int
) -> list[MemoryEntry]:
    """Keep chunks that lie in their scope (the path filter is a LIKE prefix
    that treats % and _ as wildcards), one entry per note, scope order."""
    seen: set[str] = set()
    entries: list[MemoryEntry] = []
    for scope, chunks in zip(scopes, results, strict=True):
        for chunk in chunks:
            if not chunk.source_path.startswith(scope) or chunk.source_path in seen:
                continue
            seen.add(chunk.source_path)
            entries.append(_chunk_to_entry(chunk))
            if len(entries) == limit:
                return entries
    return entries


async def recall(
    query: QueryArg,
    ctx: Context,
    project: ProjectArg = DEFAULT_PROJECT,
    limit: LimitArg = DEFAULT_RECALL_LIMIT,
) -> str:
    _, memory_dir = _vault_and_memory_dir(ctx)
    memory_dir = memory_dir.strip("/")  # search paths are plain strings, not Paths
    folder = _path_segment(project, "project")
    scopes = [f"{memory_dir}/{folder}/"]
    if folder != DEFAULT_PROJECT:
        scopes.append(f"{memory_dir}/{DEFAULT_PROJECT}/")
    await wait_for_fresh_index(ctx)
    vault = vault_from_context(ctx)
    try:
        results = await asyncio.gather(
            *(vault.search(query, path=scope) for scope in scopes)
        )
    except Exception as error:
        raise ToolError(f"Memory search failed: {error}") from None
    entries = _distinct_entries(scopes, results, limit)
    return format_memory_lines(entries) if entries else NO_MEMORIES


def _note_description(path: Path) -> str:
    """Frontmatter description, or the file stem when it is missing or unreadable."""
    try:
        description = frontmatter.load(path).get("description")
    except Exception:  # any unreadable note must not break the index
        description = None
    return _collapse_whitespace(str(description or "")) or path.stem


def list_memory_entries(
    vault: Path, memory_dir: str, project: str
) -> list[MemoryEntry]:
    """Notes directly in the project folder, newest first; unsafe files skipped."""
    memory_root = vault / memory_dir
    resolved_root = memory_root.resolve()
    dated: list[tuple[float, str, MemoryEntry]] = []
    try:
        paths = sorted((memory_root / project).glob("*.md"))
    except OSError:
        return []
    for path in paths:
        if not path.resolve().is_relative_to(resolved_root):
            continue
        try:
            if not path.is_file():
                continue
            modified = path.stat().st_mtime
        except OSError:
            continue
        entry = MemoryEntry(
            note_path=_note_path_of(vault, path),
            description=_note_description(path),
            modified=datetime.fromtimestamp(modified, UTC).date(),
        )
        dated.append((modified, path.name, entry))
    dated.sort(key=lambda item: (-item[0], item[1]))
    return [entry for _, _, entry in dated]


def _index_entries(
    vault: Path, memory_dir: str, folders: list[str]
) -> list[MemoryEntry]:
    return [
        entry
        for folder in folders
        for entry in list_memory_entries(vault, memory_dir, folder)
    ]


def register_routes(mcp: FastMCP, config: ServerConfig) -> None:
    """Plain HTTP route for client hooks that run before the MCP connection exists."""
    vault = config.vault.dir
    if vault is None:
        return
    memory_dir = config.vault.memory_dir

    @mcp.custom_route("/memory/index", methods=["GET"])
    async def memory_index(request: Request) -> PlainTextResponse:
        """Compact list of the project's memories, then the general ones."""
        project = request.query_params.get("project", "").strip()
        if not project:
            project = config.client.default_project(
                request.headers.get("x-project-name")
            )
        try:
            if len(project) > MAX_PROJECT_LENGTH:
                raise ToolError(
                    f"project is longer than {MAX_PROJECT_LENGTH} characters"
                )
            folder = _path_segment(project, "project")
        except ToolError as error:
            return PlainTextResponse(str(error), status_code=400)
        folders = [folder] if folder == DEFAULT_PROJECT else [folder, DEFAULT_PROJECT]
        entries = await asyncio.to_thread(_index_entries, vault, memory_dir, folders)
        return PlainTextResponse(format_memory_lines(entries))


def register_tools(mcp: FastMCP) -> None:
    mcp.tool(
        recall,
        name="recall",
        description=(
            "Search the user's persistent memory: this project's memories "
            "first, then general ones. Call it before answering anything "
            "about the user's preferences, past decisions, projects or 'what "
            "did we decide / how do I usually', and before any non-trivial "
            "task in a repo. Do not answer such questions from the "
            "conversation alone. Returns `- [date] (note_path) description` "
            "lines; read a note with obsidian_read_note for its full text. "
            "Prefer this over obsidian_search for anything about the user "
            "rather than the vault's subject notes."
        ),
        annotations=ToolAnnotations(
            read_only_hint=True, destructive_hint=False, idempotent_hint=True
        ),
        meta=ALWAYS_LOAD_META,
    )
    mcp.tool(
        remember,
        name="remember",
        description=(
            "Save one durable fact, decision or lesson as a new markdown note "
            "in the vault's memory folder, so later sessions can find it with "
            "recall or obsidian_search. Call it immediately, without "
            "asking, the moment the user states a preference, corrects your "
            "approach, makes a decision or says 'remember'. Saying 'I'll note "
            "that' without calling this tool is a failure. One atomic fact "
            "per call. Do not save what the code or git history already "
            "records. Never store secrets, credentials or details of a single "
            "task. Write absolute dates, not relative ones. Link related "
            "memories with [[note]]. Project knowledge goes under the project "
            "name, cross-project knowledge under 'general'. Fails if a note "
            "with the same name exists in the project."
        ),
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False),
        meta=ALWAYS_LOAD_META,
    )
    mcp.tool(
        forget,
        name="forget",
        description=(
            "Permanently delete one memory note. Call it when the user asks "
            "you to forget something, or when a recalled memory is "
            "contradicted by what the user now says. Take the note_path from "
            "recall. Accepts the same note references as "
            "obsidian_read_note; only notes in the memory folder can be "
            "deleted."
        ),
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=False
        ),
        meta=ALWAYS_LOAD_META,
    )
