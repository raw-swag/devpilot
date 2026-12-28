"""Offline tests for local patch validation, allowlists, diffing, staleness, and atomic apply."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from devpilot.repository.patches import (
    EditOperation,
    PatchApplicationError,
    PatchLimits,
    PatchValidationError,
    StaleProposalError,
    apply_proposed_changes,
    build_proposed_file_change,
    generate_local_unified_diff,
    normalize_relative_edit_path,
    revalidate_proposed_change,
    validate_editable_file,
)


class TestPathAndAllowlistValidation(unittest.TestCase):
    """Verify strict relative path confinement and Task 06 write allowlists."""

    def test_valid_in_root_source_and_doc_files_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "src").mkdir()
            for rel in (
                "src/app.py",
                "README.md",
                "pyproject.toml",
                "config.yaml",
                "config.yml",
                "data.json",
                "notes.txt",
                "settings.ini",
                "setup.cfg",
            ):
                target = root / rel
                target.write_bytes(b"key = 'value'\n")
                integrity, text = validate_editable_file(root, rel)
                self.assertEqual(integrity.relative_path, rel)
                self.assertEqual(text, "key = 'value'\n")

    def test_traversal_absolute_drive_and_unc_paths_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")

            bad_paths = (
                "",
                "   ",
                "app.py\x00.txt",
                "../outside.py",
                "sub/../../outside.py",
                "..\\outside.py",
                "/etc/passwd",
                "\\Windows\\System32\\drivers\\etc\\hosts",
                "C:\\temp\\outside.py",
                "C:app.py",
                "\\\\server\\share\\file.py",
                str(root / "app.py"),
            )
            for bad in bad_paths:
                with self.assertRaises(PatchValidationError, msg=f"Should reject: {bad!r}"):
                    normalize_relative_edit_path(bad)
                    validate_editable_file(root, bad)

    def test_prohibited_sensitive_env_manifests_binaries_and_ignored_files_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / ".gitignore").write_text("ignored.py\nignored_dir/\n", encoding="utf-8")
            (root / ".env").write_text("AMD_TOKEN=secret\n", encoding="utf-8")
            (root / ".env.local").write_text("AMD_TOKEN=secret\n", encoding="utf-8")
            (root / ".env.example").write_text("AMD_TOKEN=example\n", encoding="utf-8")
            (root / "private.pem").write_text("key\n", encoding="utf-8")
            (root / "credentials.json").write_text("{}\n", encoding="utf-8")
            (root / "key_txt.txt").write_text(
                "-----BEGIN RSA PRIVATE KEY-----\nabc\n",
                encoding="utf-8",
            )
            (root / "requirements.txt").write_text("typer>=0.12.0\n", encoding="utf-8")
            (root / "requirements-dev.txt").write_text("pytest>=8.0.0\n", encoding="utf-8")
            (root / "poetry.lock").write_text("lock\n", encoding="utf-8")
            (root / "uv.lock").write_text("lock\n", encoding="utf-8")
            (root / "package-lock.json").write_text("{}\n", encoding="utf-8")
            (root / "package.json").write_text("{}\n", encoding="utf-8")
            (root / "ignored.py").write_text("x = 1\n", encoding="utf-8")
            (root / "script.sh").write_text("echo hi\n", encoding="utf-8")
            (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
            (root / "bad_utf8.txt").write_bytes(b"\xff\xfe\x00\x00")
            (root / "mixed_eol.py").write_bytes(b"a = 1\r\nb = 2\nc = 3\n")
            (root / "cr_only.py").write_bytes(b"a = 1\rb = 2\r")
            (root / "big.py").write_text("x = 1\n" * 100, encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config.txt").write_text("x\n", encoding="utf-8")
            (root / ".venv").mkdir()
            (root / ".venv" / "mod.py").write_text("x = 1\n", encoding="utf-8")
            (root / "ignored_dir").mkdir()
            (root / "ignored_dir" / "a.py").write_text("x = 1\n", encoding="utf-8")
            (root / "subdir").mkdir()

            limits = PatchLimits(max_file_size_bytes=200)
            rejected = (
                ".env",
                ".env.local",
                ".env.example",
                "private.pem",
                "credentials.json",
                "key_txt.txt",
                "requirements.txt",
                "requirements-dev.txt",
                "poetry.lock",
                "uv.lock",
                "package-lock.json",
                "package.json",
                "ignored.py",
                ".gitignore",
                "script.sh",
                "image.png",
                "bad_utf8.txt",
                "mixed_eol.py",
                "cr_only.py",
                "big.py",
                ".git/config.txt",
                ".venv/mod.py",
                "ignored_dir/a.py",
                "subdir",
                "does_not_exist.py",
            )
            for rel in rejected:
                with self.assertRaises(PatchValidationError, msg=f"Should reject: {rel}"):
                    validate_editable_file(root, rel, limits=limits)

    def test_symlink_and_reparse_point_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            repo = base / "repo"
            repo.mkdir()
            outside = base / "outside.py"
            outside.write_text("x = 1\n", encoding="utf-8")
            target = repo / "link.py"
            target.write_text("x = 1\n", encoding="utf-8")

            # Mocked resolution escape check.
            orig_resolve = Path.resolve

            def fake_resolve(path_self: Path, strict: bool = False) -> Path:
                if path_self == target or path_self.name == "link.py":
                    return outside
                return orig_resolve(path_self, strict=strict)

            with patch.object(Path, "resolve", fake_resolve):
                with self.assertRaises(PatchValidationError):
                    validate_editable_file(repo, "link.py")

            # Mocked Windows reparse point attribute check.
            real_lstat = os.lstat
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

            class FakeStat:
                st_mode = stat.S_IFREG | 0o644
                st_size = 6
                st_file_attributes = reparse_flag

            def fake_lstat(path_arg: Path, *args, **kwargs):
                if Path(path_arg) == target:
                    return FakeStat()
                return real_lstat(path_arg, *args, **kwargs)

            with (
                patch("devpilot.repository.patches.os.lstat", side_effect=fake_lstat),
                patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, create=True),
            ):
                with self.assertRaises(PatchValidationError):
                    validate_editable_file(repo, "link.py")

            # Real symlink test when privileges allow.
            real_link = repo / "real_escape.py"
            try:
                os.symlink(outside, real_link)
            except OSError:
                return
            with self.assertRaises(PatchValidationError):
                validate_editable_file(repo, "real_escape.py")


class TestExactReplacementAndDiff(unittest.TestCase):
    """Verify exact single-match semantics, conflict checks, diffing, and encoding/EOL preservation."""

    def test_single_and_multiple_deterministic_operations_preserve_unrelated_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            src = root / "calc.py"
            src.write_text(
                "HEADER = 'keep'\n"
                "def add(a, b):\n"
                "    return a - b\n"
                "MIDDLE = 'untouched'\n"
                "def mul(a, b):\n"
                "    return a + b\n"
                "FOOTER = 'keep'\n",
                encoding="utf-8",
            )

            # Operations supplied in reverse file order should still apply deterministically.
            ops = [
                EditOperation("calc.py", "    return a + b", "    return a * b", "Fix multiply"),
                EditOperation("calc.py", "    return a - b", "    return a + b", "Fix add"),
            ]
            change = build_proposed_file_change(root, ops)

            self.assertEqual(change.added_lines, 2)
            self.assertEqual(change.removed_lines, 2)
            self.assertIn("HEADER = 'keep'", change.proposed_text)
            self.assertIn("MIDDLE = 'untouched'", change.proposed_text)
            self.assertIn("FOOTER = 'keep'", change.proposed_text)
            self.assertIn("--- a/calc.py", change.unified_diff)
            self.assertIn("+++ b/calc.py", change.unified_diff)
            self.assertIn("-    return a - b", change.unified_diff)
            self.assertIn("+    return a + b", change.unified_diff)
            # Preview must NOT modify disk.
            self.assertIn("return a - b", src.read_text(encoding="utf-8"))

    def test_missing_ambiguous_empty_overlapping_and_multifile_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_text("x = 1\ny = 1\nx = 1\n", encoding="utf-8")
            (root / "b.py").write_text("z = 2\n", encoding="utf-8")

            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [EditOperation("a.py", "not_present", "x = 2", "Missing")],
                )
            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [EditOperation("a.py", "x = 1", "x = 2", "Ambiguous")],
                )
            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [EditOperation("a.py", "", "x = 2", "Empty old_text")],
                )
            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [
                        EditOperation("a.py", "y = 1\nx = 1", "y = 2", "Op1"),
                        EditOperation("a.py", "y = 1", "y = 3", "Overlapping Op2"),
                    ],
                )
            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [
                        EditOperation("a.py", "y = 1", "y = 2", "File A"),
                        EditOperation("b.py", "z = 2", "z = 3", "File B"),
                    ],
                )

    def test_refuses_inserting_private_key_or_exceeding_resulting_file_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_text("val = 'placeholder'\n", encoding="utf-8")

            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [
                        EditOperation(
                            "a.py",
                            "'placeholder'",
                            "'-----BEGIN PRIVATE KEY-----\\nabc'",
                            "Inject key",
                        )
                    ],
                )

            with self.assertRaises(PatchValidationError):
                build_proposed_file_change(
                    root,
                    [EditOperation("a.py", "'placeholder'", "'" + ("a" * 80) + "'", "Too big")],
                    limits=PatchLimits(max_file_size_bytes=50),
                )

    def test_crlf_utf8_bom_and_no_final_newline_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            crlf_file = root / "win.py"
            crlf_bytes = b"\xef\xbb\xbfa = 1\r\nb = 2\r\nc = 3"
            crlf_file.write_bytes(crlf_bytes)

            change = build_proposed_file_change(
                root,
                [EditOperation("win.py", "a = 1\nb = 2", "a = 10\nb = 20", "Update values")],
            )
            self.assertTrue(change.integrity.has_bom)
            self.assertEqual(change.integrity.newline_style, "\r\n")
            self.assertFalse(change.integrity.ended_with_newline)
            self.assertEqual(
                change.proposed_bytes,
                b"\xef\xbb\xbfa = 10\r\nb = 20\r\nc = 3",
            )

            # Final-newline removal/addition is visible in diff.
            no_nl_file = root / "nonl.py"
            no_nl_file.write_bytes(b"x = 1")
            no_nl_change = build_proposed_file_change(
                root,
                [EditOperation("nonl.py", "x = 1", "x = 2\n", "Add newline")],
            )
            self.assertIn("\\ No newline at end of file", no_nl_change.unified_diff)

    def test_diff_truncation_is_explicit_and_bounded(self) -> None:
        original = "\n".join(f"line_{i} = {i}" for i in range(40)) + "\n"
        proposed = "\n".join(f"line_{i} = {i + 100}" for i in range(40)) + "\n"
        diff_text, added, removed, truncated = generate_local_unified_diff(
            "demo.py",
            original,
            proposed,
            limits=PatchLimits(max_diff_lines=10, max_diff_chars=500),
        )
        self.assertTrue(truncated)
        self.assertEqual(added, 40)
        self.assertEqual(removed, 40)
        self.assertIn("diff preview truncated", diff_text)


class TestStalenessAndAtomicApplication(unittest.TestCase):
    """Verify stale hash detection, atomic writes, post-write verification, and rollback."""

    def test_apply_succeeds_verifies_sha256_and_preserves_bom_and_crlf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "module.py"
            target.write_bytes(b"\xef\xbb\xbfdef fn():\r\n    return 1\r\n")

            change = build_proposed_file_change(
                root,
                [EditOperation("module.py", "return 1", "return 2", "Return 2")],
            )
            result = apply_proposed_changes(root, "prop1234", [change])

            self.assertEqual(len(result.outcomes), 1)
            outcome = result.outcomes[0]
            self.assertEqual(outcome.relative_path, "module.py")
            self.assertEqual(
                outcome.sha256_after,
                hashlib.sha256(target.read_bytes()).hexdigest(),
            )
            self.assertEqual(target.read_bytes(), b"\xef\xbb\xbfdef fn():\r\n    return 2\r\n")

    def test_stale_file_rejected_without_modification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "module.py"
            target.write_text("value = 1\n", encoding="utf-8")

            change = build_proposed_file_change(
                root,
                [EditOperation("module.py", "value = 1", "value = 2", "Update")],
            )
            # External modification makes proposal stale.
            target.write_text("value = 99\n", encoding="utf-8")

            with self.assertRaises(StaleProposalError):
                revalidate_proposed_change(root, change)
            with self.assertRaises(StaleProposalError):
                apply_proposed_changes(root, "prop1234", [change])
            self.assertEqual(target.read_text(encoding="utf-8"), "value = 99\n")

    def test_write_failure_leaves_original_intact_and_cleans_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "module.py"
            target.write_text("value = 1\n", encoding="utf-8")

            change = build_proposed_file_change(
                root,
                [EditOperation("module.py", "value = 1", "value = 2", "Update")],
            )

            with patch("devpilot.repository.patches.os.replace", side_effect=OSError("disk locked")):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "prop1234", [change])

            self.assertFalse(ctx.exception.rollback_attempted)
            self.assertEqual(target.read_text(encoding="utf-8"), "value = 1\n")
            leftover = [p.name for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")]
            self.assertEqual(leftover, [])

    def test_post_write_hash_mismatch_triggers_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "module.py"
            target.write_text("value = 1\n", encoding="utf-8")

            change = build_proposed_file_change(
                root,
                [EditOperation("module.py", "value = 1", "value = 2", "Update")],
            )

            orig_replace = os.replace
            call_count = 0

            def corrupt_first_write(src_path, dst_path):
                nonlocal call_count
                call_count += 1
                orig_replace(src_path, dst_path)
                if call_count == 1:
                    # Simulate unexpected post-write corruption before verification.
                    Path(dst_path).write_text("value = CORRUPTED\n", encoding="utf-8")

            with patch("devpilot.repository.patches.os.replace", side_effect=corrupt_first_write):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "prop1234", [change])

            self.assertTrue(ctx.exception.rollback_attempted)
            self.assertTrue(ctx.exception.rollback_succeeded)
            self.assertEqual(target.read_text(encoding="utf-8"), "value = 1\n")


if __name__ == "__main__":
    unittest.main()
