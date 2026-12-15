from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from mcps.config import ServerConfig, VaultSettings
from mcps.server import create_server, main, parse_args


class TestParseArgs:
    def test_parse_args_returns_vault_path_when_provided(self, tmp_path: Path):
        result = parse_args(["--vault", str(tmp_path)])

        assert result.vault == tmp_path

    def test_parse_args_returns_none_vault_when_not_provided(self):
        result = parse_args([])

        assert result.vault is None

    def test_parse_args_sets_reindex_flag(self):
        result = parse_args(["--reindex"])

        assert result.reindex is True


class TestMain:
    @patch("mcps.server.create_config")
    @patch("mcps.server.httpx.AsyncClient")
    @patch("mcps.server.create_vault")
    def test_main_reindex_runs_update_index_and_returns_zero(
        self,
        mock_create_vault,
        mock_async_client,
        mock_create_config,
        tmp_path: Path,
    ):
        mock_create_config.return_value = ServerConfig(vault=VaultSettings(VAULT=tmp_path))
        mock_async_client.return_value.__aenter__ = AsyncMock(
            return_value=AsyncMock()
        )
        mock_async_client.return_value.__aexit__ = AsyncMock(return_value=False)
        fake_vault = AsyncMock()
        mock_create_vault.return_value.__aenter__ = AsyncMock(
            return_value=fake_vault
        )
        mock_create_vault.return_value.__aexit__ = AsyncMock(return_value=False)

        result = main(["--vault", str(tmp_path), "--reindex"])

        assert result == 0
        fake_vault.update_index.assert_awaited_once()

    @patch("mcps.server.create_config")
    def test_main_reindex_returns_nonzero_for_missing_vault_dir(
        self,
        mock_create_config,
        tmp_path: Path,
    ):
        missing_path = tmp_path / "missing"
        mock_create_config.return_value = ServerConfig(vault=VaultSettings(VAULT=missing_path))

        result = main(["--reindex"])

        assert result != 0

    @patch("mcps.server.setup_logging")
    @patch("mcps.server.create_config")
    @patch("mcps.server.create_server")
    def test_main_server_mode_creates_and_starts_server(
        self,
        mock_create_server,
        mock_create_config,
        mock_setup_logging,
    ):
        config = ServerConfig(vault=VaultSettings(VAULT=None))
        mock_create_config.return_value = config
        mock_server = mock_create_server.return_value
        mock_server.start = AsyncMock()

        result = main([])

        assert result == 0
        mock_create_server.assert_called_once_with(config)
        mock_server.start.assert_awaited_once()


def instructions_for(vault: Path | None) -> str:
    server = create_server(ServerConfig(vault=VaultSettings(VAULT=vault)))
    return server.mcp.instructions or ""


def normalized(text: str) -> str:
    return " ".join(text.split())


class TestServerInstructions:
    def test_without_vault_mentions_only_web_research(self):
        text = instructions_for(None)

        assert "web_research" in text
        vault_only = (
            "obsidian_",
            "skill://",
            "recall",
            "remember",
            "forget",
            "Knowledge base",
        )
        for phrase in vault_only:
            assert phrase not in text

    def test_with_vault_puts_memory_first_then_web_then_vault(self, tmp_path: Path):
        text = instructions_for(tmp_path)

        assert (
            text.index("Persistent memory")
            < text.index("web_research")
            < text.index("obsidian_search")
        )

    def test_sent_text_has_no_leaked_indentation(self, tmp_path: Path):
        lines = instructions_for(tmp_path).splitlines()

        for previous, line in pairwise(lines):
            if not line[:1].isspace():
                continue
            assert line.startswith("  ") and not line[2:3].isspace(), line
            assert previous.startswith(("- ", "  ")), line

    @pytest.mark.parametrize(
        "phrase",
        [
            "Persistent memory.",
            "Memories in <memory> blocks",
            "counts only if you call remember",
            "how they usually work",
            "releases, prices, current docs",
            "topics the user keeps notes on",
            "Obsidian markdown with YAML frontmatter",
            "Descent (broad → narrow)",
            "List them when a task creates or restructures notes",
            "Call recall(query, project)",
            "Call remember immediately, without asking",
            "Call forget when asked to forget",
            "Never store secrets",
            "documented in the `Tags` note",
            "documented in the `Folders` note",
            "documented in the `Relations` note",
            "obsidian_traverse_relations: you have a note path",
            "full vault paths without extension",
        ],
    )
    def test_wording_includes_audit_phrase(self, tmp_path: Path, phrase: str):
        assert phrase in normalized(instructions_for(tmp_path))

    @pytest.mark.parametrize(
        "phrase",
        [
            "PERSISTENT MEMORY",
            "is a failure",
            "proactively",
            "Wikipedia",
            "16 typed",
            "List them before using server tools",
            "past decisions, projects",
        ],
    )
    def test_wording_drops_obsolete_phrase(self, tmp_path: Path, phrase: str):
        assert phrase not in normalized(instructions_for(tmp_path))
