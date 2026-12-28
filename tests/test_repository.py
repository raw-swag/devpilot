"""Offline tests for repository discovery, safety, search, Git ops, and context."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from devpilot.repository import (
    RepositoryContextService,
    RepositoryError,
    RepositoryLimits,
    discover_files,
    inspect_git_status,
    read_source_excerpt,
    resolve_repo_path,
    resolve_repository_root,
    search_repository,
)


class TestRepositorySafetyAndDiscovery(unittest.TestCase):
    """Verify root validation, filtering, traversal defense, and bounded reading."""

    def test_resolve_repository_root_rejects_missing_or_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample_file = root / "file.py"
            sample_file.write_text("print('hi')\n", encoding="utf-8")

            with self.assertRaises(RepositoryError):
                resolve_repository_root(root / "does_not_exist")
            with self.assertRaises(RepositoryError):
                resolve_repository_root(sample_file)

            resolved = resolve_repository_root(root)
            self.assertEqual(resolved.path, root.resolve())
            self.assertFalse(resolved.is_git_repo)

    def test_discovery_excludes_secrets_binaries_oversized_and_gitignore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / ".gitignore").write_text("*.log\nignored_dir/\n!.env\n", encoding="utf-8")
            (root / ".env").write_text("AMD_TOKEN=supersecret\n", encoding="utf-8")
            (root / ".env.local").write_text("SECRET=123\n", encoding="utf-8")
            (root / ".env.example").write_text("AMD_TOKEN=placeholder\n", encoding="utf-8")
            (root / "private.pem").write_text("secret key", encoding="utf-8")
            (root / "credentials.json").write_text('{"key": "secret"}', encoding="utf-8")
            (root / "app.log").write_text("ignored log\n", encoding="utf-8")
            (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
            (root / "binary.dat").write_bytes(b"abc\x00def")
            (root / "huge.py").write_text("x = 1\n" * 500, encoding="utf-8")

            for dirname in (".git", ".venv", "__pycache__", "node_modules", "ignored_dir"):
                sub = root / dirname
                sub.mkdir()
                (sub / "ignored.py").write_text("x = 1\n", encoding="utf-8")

            src = root / "src"
            src.mkdir()
            (src / "auth.py").write_text("def authenticate():\n    return True\n", encoding="utf-8")

            limits = RepositoryLimits(max_file_size_bytes=200)
            result = discover_files(root, limits=limits)
            paths = [item.relative_path for item in result.included_files]

            self.assertIn("src/auth.py", paths)
            self.assertIn(".env.example", paths)
            for forbidden in (
                ".env",
                ".env.local",
                "private.pem",
                "credentials.json",
                "app.log",
                "image.png",
                "binary.dat",
                "huge.py",
                ".git/ignored.py",
                ".venv/ignored.py",
                "__pycache__/ignored.py",
                "node_modules/ignored.py",
                "ignored_dir/ignored.py",
            ):
                self.assertNotIn(forbidden, paths)

    def test_discovery_enforces_max_discovered_files_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for idx in range(6):
                (root / f"file_{idx}.py").write_text(f"val = {idx}\n", encoding="utf-8")

            result = discover_files(root, limits=RepositoryLimits(max_discovered_files=3))
            self.assertEqual(len(result.included_files), 3)
            self.assertTrue(result.truncated)

    def test_path_traversal_and_sensitive_read_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            repo = base / "repo"
            repo.mkdir()
            outside = base / "outside.txt"
            outside.write_text("outside secret", encoding="utf-8")
            (repo / ".env").write_text("AMD_TOKEN=abc\n", encoding="utf-8")
            (repo / "key_in_txt.txt").write_text(
                "-----BEGIN RSA PRIVATE KEY-----\nabc\n",
                encoding="utf-8",
            )

            with self.assertRaises(RepositoryError):
                resolve_repo_path(repo, "../outside.txt")
            with self.assertRaises(RepositoryError):
                resolve_repo_path(repo, str(outside))
            with self.assertRaises(RepositoryError):
                read_source_excerpt(repo, "../outside.txt")
            with self.assertRaises(RepositoryError):
                read_source_excerpt(repo, ".env")
            with self.assertRaises(RepositoryError):
                read_source_excerpt(repo, "key_in_txt.txt")

    def test_symlink_escape_rejected_when_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            repo = base / "repo"
            repo.mkdir()
            outside = base / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            link_path = repo / "escape.txt"

            try:
                os.symlink(outside, link_path)
            except OSError:
                self.skipTest("Symlink creation requires elevated privileges on this Windows host.")

            with self.assertRaises(RepositoryError):
                resolve_repo_path(repo, "escape.txt")
            result = discover_files(repo)
            self.assertEqual(result.included_files, [])
            self.assertGreaterEqual(result.excluded_reasons.get("symlink_escape", 0), 1)

    def test_symlink_escape_rejected_with_mocked_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            repo = base / "repo"
            repo.mkdir()
            outside = base / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            inside = repo / "link.txt"
            inside.write_text("placeholder", encoding="utf-8")

            orig_resolve = Path.resolve

            def fake_resolve(path_self: Path, strict: bool = False) -> Path:
                if path_self == inside or path_self.name == "link.txt":
                    return outside
                return orig_resolve(path_self, strict=strict)

            with patch.object(Path, "resolve", fake_resolve):
                with self.assertRaises(RepositoryError):
                    resolve_repo_path(repo, "link.txt")

    def test_bounded_source_reading_line_ranges_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            content = "\n".join(f"line_{i}" for i in range(1, 21))
            (root / "sample.py").write_text(content, encoding="utf-8")

            excerpt = read_source_excerpt(
                root,
                "sample.py",
                start_line=5,
                end_line=15,
                limits=RepositoryLimits(max_read_lines=4),
            )
            self.assertEqual(excerpt.start_line, 5)
            self.assertEqual(excerpt.end_line, 8)
            self.assertEqual(excerpt.total_lines, 20)
            self.assertTrue(excerpt.truncated)
            self.assertIn("5: line_5", excerpt.content)
            self.assertIn("8: line_8", excerpt.content)


class TestRepositorySearchAndContext(unittest.TestCase):
    """Verify search ranking, limits, and untrusted context framing."""

    def test_search_detects_symbols_and_respects_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_text("call_auth = login_user()\n", encoding="utf-8")
            (root / "b.py").write_text("def login_user():\n    return True\n", encoding="utf-8")
            (root / ".env").write_text("login_user=secret\n", encoding="utf-8")

            res = search_repository(root, "login_user", context_lines=1)
            self.assertEqual(res.total_matches_found, 2)
            # Declaration match in b.py ranks first; .env is excluded.
            self.assertEqual(res.matches[0].relative_path, "b.py")
            self.assertTrue(res.matches[0].is_symbol_match)
            self.assertEqual(res.matches[0].line_number, 1)

            limited = search_repository(
                root,
                "login_user",
                limits=RepositoryLimits(max_search_results=1),
            )
            self.assertEqual(len(limited.matches), 1)
            self.assertTrue(limited.truncated)

            with self.assertRaises(RepositoryError):
                search_repository(root, "   ")

    def test_context_service_ranks_bounds_and_marks_untrusted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / ".env").write_text("AMD_TOKEN=topsecret123\n", encoding="utf-8")
            (root / "auth.py").write_text(
                "def verify_session(token):\n    return bool(token)\n" + ("# pad\n" * 40),
                encoding="utf-8",
            )
            (root / "notes.txt").write_text("unrelated file\n", encoding="utf-8")

            service = RepositoryContextService(
                root,
                limits=RepositoryLimits(max_total_context_chars=250),
            )
            ctx = service.gather_context("Where is verify_session implemented?")
            formatted = ctx.format_for_prompt()

            self.assertIn("UNTRUSTED REPOSITORY REFERENCE DATA", formatted)
            self.assertIn("auth.py", formatted)
            self.assertNotIn("topsecret123", formatted)
            self.assertLessEqual(ctx.total_chars, 250)

            empty_ctx = service.gather_context("nonexistent_xyz_symbol")
            self.assertEqual(empty_ctx.excerpts, [])
            self.assertIn("No matching source files", empty_ctx.format_for_prompt())


class TestReadOnlyGitInspection(unittest.TestCase):
    """Verify read-only Git parsing using a temporary repository and failure mocks."""

    def test_inspect_real_temp_git_repo_excludes_secret_diffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            try:
                init = subprocess.run(
                    ["git", "init", "-b", "main"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    shell=False,
                    check=False,
                )
            except FileNotFoundError:
                self.skipTest("git is not installed on PATH.")
            if init.returncode != 0:
                self.skipTest("git init unavailable in test environment.")

            subprocess.run(
                ["git", "config", "user.name", "Test User"],
                cwd=str(root),
                check=True,
                shell=False,
            )
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=str(root),
                check=True,
                shell=False,
            )
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            (root / "secret.pem").write_text("old_pem\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py", "secret.pem"], cwd=str(root), check=True, shell=False)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), capture_output=True, check=True, shell=False)

            # Modify both tracked files and add an untracked file.
            (root / "app.py").write_text("x = 2\n", encoding="utf-8")
            (root / "secret.pem").write_text("SECRET_PEM_VALUE\n", encoding="utf-8")
            (root / "new_file.py").write_text("y = 3\n", encoding="utf-8")

            summary = inspect_git_status(root, include_diff=True)
            self.assertTrue(summary.available)
            self.assertTrue(summary.is_git_repo)
            self.assertEqual(summary.branch, "main")
            self.assertIn("new_file.py", summary.untracked_files)
            self.assertIn("x = 2", summary.diff_excerpt)
            self.assertNotIn("SECRET_PEM_VALUE", summary.diff_excerpt)

    def test_git_unavailable_and_timeout_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with patch(
                "devpilot.repository.git_ops.subprocess.run",
                side_effect=FileNotFoundError,
            ):
                missing = inspect_git_status(root)
            self.assertFalse(missing.available)
            self.assertIn("not installed", missing.error or "")

            with patch(
                "devpilot.repository.git_ops.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["git"], timeout=5.0),
            ):
                timed_out = inspect_git_status(root)
            self.assertFalse(timed_out.available)
            self.assertIn("timed out", timed_out.error or "")


if __name__ == "__main__":
    unittest.main()
