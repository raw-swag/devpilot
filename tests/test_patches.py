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
    analyze_cross_file_references,
    apply_proposed_changes,
    build_changeset_changes,
    build_proposed_file_change,
    format_changeset_diff,
    generate_local_unified_diff,
    normalize_relative_edit_path,
    revalidate_proposed_change,
    validate_editable_file,
    validate_python_syntax_ast,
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
            target.write_bytes(b"value = 1\n")

            change = build_proposed_file_change(
                root,
                [EditOperation("module.py", "value = 1", "value = 2", "Update")],
            )

            # Case 1: Post-write verification reports mismatch while disk holds sha256_after ->
            # unified recovery verifies sha256_after and restores original cleanly.
            orig_replace = os.replace
            orig_read_bytes = Path.read_bytes
            replaced = False
            post_write_read_done = False

            def track_replace(src_path, dst_path):
                nonlocal replaced
                res = orig_replace(src_path, dst_path)
                if Path(dst_path) == change.integrity.resolved_path:
                    replaced = True
                return res

            def fake_post_write_mismatch(path_self: Path) -> bytes:
                nonlocal post_write_read_done
                data = orig_read_bytes(path_self)
                if (
                    replaced
                    and not post_write_read_done
                    and path_self == change.integrity.resolved_path
                ):
                    post_write_read_done = True
                    return b"transient-read-mismatch\n"
                return data

            with (
                patch("devpilot.repository.patches.os.replace", side_effect=track_replace),
                patch.object(Path, "read_bytes", fake_post_write_mismatch),
            ):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "prop1234", [change])

            self.assertTrue(ctx.exception.rollback_attempted)
            self.assertTrue(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.restored_files, ("module.py",))
            self.assertEqual(target.read_bytes(), b"value = 1\n")

            # Case 2: Actual unknown third-party bytes on disk after os.replace ->
            # recovery refuses to overwrite unknown content and reports uncertainty.
            fresh_change = build_proposed_file_change(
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
                    Path(dst_path).write_bytes(b"value = CORRUPTED\n")

            with patch("devpilot.repository.patches.os.replace", side_effect=corrupt_first_write):
                with self.assertRaises(PatchApplicationError) as ctx2:
                    apply_proposed_changes(root, "prop1235", [fresh_change])

            self.assertFalse(ctx2.exception.rollback_succeeded)
            self.assertEqual(ctx2.exception.uncertain_files, ("module.py",))
            self.assertEqual(target.read_bytes(), b"value = CORRUPTED\n")


class TestMultiFileChangeSetAndTransactions(unittest.TestCase):
    """Verify multi-file validation, AST checks, diff bounds, identity, and rollback."""

    def test_build_changeset_groups_files_checks_ast_without_executing_and_reports_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "helper.py").write_bytes(
                b"def old_helper():\n    raise RuntimeError('must not execute')\n"
            )
            (root / "caller.py").write_bytes(
                b"from helper import old_helper\r\ndef run():\r\n    return old_helper()\r\n"
            )
            (root / "extra_ref.py").write_bytes(
                b"# still mentions old_helper in docs\n"
            )

            ops = [
                EditOperation("helper.py", "def old_helper():", "def new_helper():", "Rename def"),
                EditOperation("./caller.py", "from helper import old_helper", "from helper import new_helper", "Update import"),
                EditOperation("caller.py", "return old_helper()", "return new_helper()", "Update call"),
            ]
            changes = build_changeset_changes(root, ops)
            self.assertEqual([c.relative_path for c in changes], ["helper.py", "caller.py"])
            self.assertEqual(changes[1].integrity.newline_style, "\r\n")

            impact = analyze_cross_file_references(root, changes)
            self.assertTrue(impact.syntax_check.passed)
            self.assertIn("helper.py", impact.syntax_check.checked_files)
            self.assertIn("extra_ref.py", impact.referenced_unmodified_files)
            self.assertTrue(any("not a complete" in lim.lower() for lim in impact.limitations))

    def test_ast_syntax_error_rejects_entire_changeset_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_bytes(b"x = 1\n")
            (root / "b.py").write_bytes(b"def ok():\n    return 1\n")

            ops = [
                EditOperation("a.py", "x = 1", "x = 2", "Valid edit"),
                EditOperation("b.py", "def ok():", "def broken(:", "Invalid syntax"),
            ]
            with self.assertRaises(PatchValidationError) as ctx:
                build_changeset_changes(root, ops)
            self.assertIn("b.py", str(ctx.exception))
            self.assertIn("line 1", str(ctx.exception))
            self.assertEqual((root / "a.py").read_bytes(), b"x = 1\n")

    def test_changeset_limits_duplicate_ops_and_combined_diff_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for idx in range(4):
                (root / f"f{idx}.py").write_bytes(f"val_{idx} = {idx}\n".encode("utf-8"))

            # Duplicate identical operation rejected.
            with self.assertRaises(PatchValidationError):
                build_changeset_changes(
                    root,
                    [
                        EditOperation("f0.py", "val_0 = 0", "val_0 = 1", "Op1"),
                        EditOperation("./f0.py", "val_0 = 0", "val_0 = 2", "Dup Op2"),
                    ],
                )

            # Max files limit enforced.
            with self.assertRaises(PatchValidationError):
                build_changeset_changes(
                    root,
                    [EditOperation(f"f{i}.py", f"val_{i} = {i}", f"val_{i} = 9", "Edit") for i in range(4)],
                    limits=PatchLimits(max_files_per_proposal=3),
                )

            # Aggregate resulting bytes limit enforced.
            with self.assertRaises(PatchValidationError):
                build_changeset_changes(
                    root,
                    [
                        EditOperation("f0.py", "val_0 = 0", "val_0 = '" + ("a" * 30) + "'", "Grow 0"),
                        EditOperation("f1.py", "val_1 = 1", "val_1 = '" + ("b" * 30) + "'", "Grow 1"),
                    ],
                    limits=PatchLimits(max_aggregate_resulting_bytes=50),
                )

            changes = build_changeset_changes(
                root,
                [
                    EditOperation("f0.py", "val_0 = 0", "val_0 = 10", "Update f0"),
                    EditOperation("f1.py", "val_1 = 1", "val_1 = 11", "Update f1"),
                ],
            )
            combined, truncated, affected = format_changeset_diff(
                changes,
                limits=PatchLimits(max_diff_lines=5, max_diff_chars=500),
            )
            self.assertTrue(truncated)
            self.assertIn("f1.py", affected)
            self.assertIn("combined diff preview truncated", combined)

    def test_prepare_failure_cleans_all_temp_files_and_leaves_originals_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_bytes(b"a = 1\n")
            (root / "b.py").write_bytes(b"b = 1\n")

            changes = build_changeset_changes(
                root,
                [
                    EditOperation("a.py", "a = 1", "a = 2", "Edit a"),
                    EditOperation("b.py", "b = 1", "b = 2", "Edit b"),
                ],
            )

            from devpilot.repository import patches as patches_mod

            orig_create = patches_mod._create_verified_temp_file
            count = 0

            def fail_second_temp(target_path, payload, expected_sha, mode):
                nonlocal count
                count += 1
                if count == 2:
                    raise OSError("temp write failed on second file")
                return orig_create(target_path, payload, expected_sha, mode)

            with patch.object(patches_mod, "_create_verified_temp_file", side_effect=fail_second_temp):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "prep0001", changes)

            self.assertEqual(ctx.exception.status, "aborted_before_write")
            self.assertFalse(ctx.exception.rollback_attempted)
            self.assertEqual((root / "a.py").read_bytes(), b"a = 1\n")
            self.assertEqual((root / "b.py").read_bytes(), b"b = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_multi_file_apply_succeeds_and_rollback_restores_in_reverse_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            (root / "three.py").write_bytes(b"v3 = 1\n")
            (root / "unrelated.py").write_bytes(b"keep = True\n")

            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                    EditOperation("three.py", "v3 = 1", "v3 = 2", "Edit 3"),
                ],
            )

            # Failure during replacement of two.py must stop before three.py and roll back one.py.
            orig_replace = os.replace
            replace_calls: list[str] = []

            def fail_on_second_replace(src_path, dst_path):
                replace_calls.append(Path(dst_path).name)
                if len(replace_calls) == 2:
                    raise OSError("replace failed on two.py")
                return orig_replace(src_path, dst_path)

            with patch("devpilot.repository.patches.os.replace", side_effect=fail_on_second_replace):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "multi001", changes)

            self.assertEqual(ctx.exception.status, "failed_rolled_back")
            self.assertTrue(ctx.exception.rollback_attempted)
            self.assertTrue(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.changed_files, ("one.py",))
            self.assertEqual(ctx.exception.restored_files, ("one.py",))
            self.assertEqual(ctx.exception.uncertain_files, ())
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 1\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")
            self.assertEqual((root / "three.py").read_bytes(), b"v3 = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

            # Now test incomplete rollback reporting when rollback itself fails.
            changes_for_incomplete = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                    EditOperation("three.py", "v3 = 1", "v3 = 2", "Edit 3"),
                ],
            )
            replace_calls.clear()

            def fail_second_and_rollback(src_path, dst_path):
                replace_calls.append(Path(dst_path).name)
                if len(replace_calls) in {2, 3}:
                    raise OSError("disk error during replace/rollback")
                return orig_replace(src_path, dst_path)

            with patch("devpilot.repository.patches.os.replace", side_effect=fail_second_and_rollback):
                with self.assertRaises(PatchApplicationError) as ctx2:
                    apply_proposed_changes(root, "multi002", changes_for_incomplete)

            self.assertEqual(ctx2.exception.status, "failed_rollback_incomplete")
            self.assertFalse(ctx2.exception.rollback_succeeded)
            self.assertEqual(ctx2.exception.uncertain_files, ("one.py",))

            # Clean multi-file success verifies all hashes and leaves unrelated.py untouched.
            (root / "one.py").write_bytes(b"v1 = 1\n")
            fresh_changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                    EditOperation("three.py", "v3 = 1", "v3 = 2", "Edit 3"),
                ],
            )
            result = apply_proposed_changes(root, "multi003", fresh_changes)
            self.assertEqual(result.status, "succeeded")
            self.assertEqual(len(result.outcomes), 3)
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 2\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 2\n")
            self.assertEqual((root / "three.py").read_bytes(), b"v3 = 2\n")
            self.assertEqual((root / "unrelated.py").read_bytes(), b"keep = True\n")

    def test_identity_change_detected_during_revalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "mod.py"
            target.write_bytes(b"x = 1\n")
            change = build_proposed_file_change(
                root,
                [EditOperation("mod.py", "x = 1", "x = 2", "Bump")],
            )
            # Replace file with identical bytes (same SHA-256) but simulated changed inode.
            tampered_integrity = type(change.integrity)(
                **{
                    **change.integrity.__dict__,
                    "st_ino": (change.integrity.st_ino or 100) + 99999,
                }
            )
            tampered_change = type(change)(
                **{
                    **change.__dict__,
                    "integrity": tampered_integrity,
                }
            )
            with self.assertRaises(StaleProposalError):
                revalidate_proposed_change(root, tampered_change)


class TestInterruptSafetyAndRecovery(unittest.TestCase):
    """Verify deterministic KeyboardInterrupt cleanup, recovery, and leftover temp reporting."""

    def test_keyboard_interrupt_during_second_temp_prep_cleans_all_temps_and_preserves_originals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_bytes(b"a = 1\n")
            (root / "b.py").write_bytes(b"b = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("a.py", "a = 1", "a = 2", "Edit a"),
                    EditOperation("b.py", "b = 1", "b = 2", "Edit b"),
                ],
            )

            from devpilot.repository import patches as patches_mod

            orig_fsync = patches_mod.os.fsync
            fsync_calls = 0

            def interrupt_on_second_fsync(fd: int) -> None:
                nonlocal fsync_calls
                fsync_calls += 1
                if fsync_calls == 2:
                    raise KeyboardInterrupt
                orig_fsync(fd)

            with patch.object(patches_mod.os, "fsync", side_effect=interrupt_on_second_fsync):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "intr0001", changes)

            self.assertTrue(ctx.exception.interrupted)
            self.assertEqual(ctx.exception.status, "interrupted_before_write")
            self.assertFalse(ctx.exception.rollback_attempted)
            self.assertEqual(ctx.exception.changed_files, ())
            self.assertEqual(ctx.exception.leftover_temp_files, ())
            self.assertEqual((root / "a.py").read_bytes(), b"a = 1\n")
            self.assertEqual((root / "b.py").read_bytes(), b"b = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_keyboard_interrupt_during_prep_with_failed_cleanup_reports_leftover_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_bytes(b"a = 1\n")
            (root / "b.py").write_bytes(b"b = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("a.py", "a = 1", "a = 2", "Edit a"),
                    EditOperation("b.py", "b = 1", "b = 2", "Edit b"),
                ],
            )

            from devpilot.repository import patches as patches_mod

            orig_fsync = patches_mod.os.fsync
            fsync_calls = 0

            def interrupt_on_second_fsync(fd: int) -> None:
                nonlocal fsync_calls
                fsync_calls += 1
                if fsync_calls == 2:
                    raise KeyboardInterrupt
                orig_fsync(fd)

            with (
                patch.object(patches_mod.os, "fsync", side_effect=interrupt_on_second_fsync),
                patch.object(Path, "unlink", side_effect=OSError("cannot unlink temp")),
            ):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "intr0002", changes)

            self.assertTrue(ctx.exception.interrupted)
            self.assertEqual(ctx.exception.status, "interrupted_before_write")
            self.assertGreaterEqual(len(ctx.exception.leftover_temp_files), 1)
            for leftover in ctx.exception.leftover_temp_files:
                self.assertIn(".devpilot_tmp_", leftover)
            # Clean up manually after test.
            for p in root.iterdir():
                if p.name.startswith(".devpilot_tmp_"):
                    os.unlink(p)

    def test_keyboard_interrupt_before_first_replace_cleans_all_prepared_temps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_bytes(b"a = 1\n")
            (root / "b.py").write_bytes(b"b = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("a.py", "a = 1", "a = 2", "Edit a"),
                    EditOperation("b.py", "b = 1", "b = 2", "Edit b"),
                ],
            )

            with patch("devpilot.repository.patches.os.replace", side_effect=KeyboardInterrupt):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "intr0003", changes)

            self.assertTrue(ctx.exception.interrupted)
            self.assertEqual(ctx.exception.status, "interrupted_before_write")
            self.assertFalse(ctx.exception.rollback_attempted)
            self.assertEqual((root / "a.py").read_bytes(), b"a = 1\n")
            self.assertEqual((root / "b.py").read_bytes(), b"b = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_keyboard_interrupt_after_os_replace_before_bookkeeping_recovers_changed_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                ],
            )

            orig_replace = os.replace
            calls = 0

            def replace_then_interrupt(src_path, dst_path):
                nonlocal calls
                calls += 1
                orig_replace(src_path, dst_path)
                if calls == 1:
                    # Simulate Ctrl+C right after os.replace succeeded on one.py, before bookkeeping.
                    raise KeyboardInterrupt

            with patch("devpilot.repository.patches.os.replace", side_effect=replace_then_interrupt):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "intr0004", changes)

            self.assertTrue(ctx.exception.interrupted)
            self.assertEqual(ctx.exception.status, "interrupted_rolled_back")
            self.assertTrue(ctx.exception.rollback_attempted)
            self.assertTrue(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.changed_files, ("one.py",))
            self.assertEqual(ctx.exception.restored_files, ("one.py",))
            self.assertEqual(ctx.exception.uncertain_files, ())
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 1\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_keyboard_interrupt_before_second_replace_restores_first_and_cleans_unused_temp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                ],
            )

            orig_replace = os.replace
            calls = 0

            def interrupt_on_second_replace(src_path, dst_path):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                return orig_replace(src_path, dst_path)

            with patch("devpilot.repository.patches.os.replace", side_effect=interrupt_on_second_replace):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "intr0005", changes)

            self.assertTrue(ctx.exception.interrupted)
            self.assertEqual(ctx.exception.status, "interrupted_rolled_back")
            self.assertTrue(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.restored_files, ("one.py",))
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 1\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_interrupted_recovery_skips_third_party_modified_file_and_partial_recovery_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            (root / "three.py").write_bytes(b"v3 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                    EditOperation("three.py", "v3 = 1", "v3 = 2", "Edit 3"),
                ],
            )

            # Case A: one.py and two.py replaced; external process writes unknown bytes to three.py;
            # Ctrl+C triggers on three.py -> one.py & two.py restored in reverse order, three.py NOT overwritten.
            orig_replace = os.replace
            calls = 0

            def external_edit_then_interrupt(src_path, dst_path):
                nonlocal calls
                calls += 1
                if calls == 3:
                    (root / "three.py").write_bytes(b"EXTERNAL_THIRD_PARTY = True\n")
                    raise KeyboardInterrupt
                return orig_replace(src_path, dst_path)

            with patch("devpilot.repository.patches.os.replace", side_effect=external_edit_then_interrupt):
                with self.assertRaises(PatchApplicationError) as ctx_a:
                    apply_proposed_changes(root, "intr0006", changes)

            self.assertEqual(ctx_a.exception.status, "interrupted_rollback_incomplete")
            self.assertFalse(ctx_a.exception.rollback_succeeded)
            self.assertEqual(ctx_a.exception.restored_files, ("two.py", "one.py"))
            self.assertEqual(ctx_a.exception.uncertain_files, ("three.py",))
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 1\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")
            self.assertEqual((root / "three.py").read_bytes(), b"EXTERNAL_THIRD_PARTY = True\n")

            # Case B: recovery fails for one.py while two.py still restores cleanly.
            (root / "three.py").write_bytes(b"v3 = 1\n")
            fresh_changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                    EditOperation("three.py", "v3 = 1", "v3 = 2", "Edit 3"),
                ],
            )
            calls = 0

            def fail_restore_of_one(src_path, dst_path):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise KeyboardInterrupt
                if calls == 5:
                    # During recovery: call 4 restores two.py, call 5 attempts to restore one.py.
                    raise OSError("recovery failure on one.py")
                return orig_replace(src_path, dst_path)

            with patch("devpilot.repository.patches.os.replace", side_effect=fail_restore_of_one):
                with self.assertRaises(PatchApplicationError) as ctx_b:
                    apply_proposed_changes(root, "intr0007", fresh_changes)

            self.assertEqual(ctx_b.exception.status, "interrupted_rollback_incomplete")
            self.assertFalse(ctx_b.exception.rollback_succeeded)
            self.assertEqual(ctx_b.exception.restored_files, ("two.py",))
            self.assertEqual(ctx_b.exception.uncertain_files, ("one.py",))
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 2\n")
            self.assertEqual((root / "three.py").read_bytes(), b"v3 = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])


class TestTransactionIntegrityAndCleanupReporting(unittest.TestCase):
    """Verify Task 07.2 per-target revalidation, hash-aware recovery, and cleanup tracking."""

    def test_later_target_modified_after_first_replace_is_preserved_and_earlier_restored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                ],
            )

            orig_replace = os.replace
            calls = 0

            def mutate_two_after_one_replaced(src_path, dst_path):
                nonlocal calls
                calls += 1
                res = orig_replace(src_path, dst_path)
                if calls == 1:
                    # External process modifies two.py right after one.py is replaced.
                    (root / "two.py").write_bytes(b"EXTERNAL_TWO = 999\n")
                return res

            with patch("devpilot.repository.patches.os.replace", side_effect=mutate_two_after_one_replaced):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "race0001", changes)

            self.assertEqual(ctx.exception.status, "failed_rollback_incomplete")
            self.assertTrue(ctx.exception.rollback_attempted)
            self.assertFalse(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.restored_files, ("one.py",))
            self.assertEqual(ctx.exception.uncertain_files, ("two.py",))
            self.assertEqual(ctx.exception.leftover_temp_files, ())
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 1\n")
            self.assertEqual((root / "two.py").read_bytes(), b"EXTERNAL_TWO = 999\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_ordinary_rollback_preserves_third_party_edit_on_already_replaced_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                ],
            )

            orig_replace = os.replace
            calls = 0

            def tamper_one_then_fail_two(src_path, dst_path):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return orig_replace(src_path, dst_path)
                if calls == 2:
                    # Third party overwrites one.py before two.py fails replacement.
                    (root / "one.py").write_bytes(b"THIRD_PARTY_ON_ONE\n")
                    raise OSError("replace failed on two.py")
                return orig_replace(src_path, dst_path)

            with patch("devpilot.repository.patches.os.replace", side_effect=tamper_one_then_fail_two):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "ord0001", changes)

            self.assertEqual(ctx.exception.status, "failed_rollback_incomplete")
            self.assertFalse(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.uncertain_files, ("one.py",))
            self.assertEqual((root / "one.py").read_bytes(), b"THIRD_PARTY_ON_ONE\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_recovery_rechecks_target_hash_immediately_before_rollback_replace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                ],
            )

            from devpilot.repository import patches as patches_mod

            orig_replace = os.replace
            orig_create_tmp = patches_mod._create_verified_temp_file
            prep_done = False

            def fail_second_replace(src_path, dst_path):
                nonlocal prep_done
                if Path(dst_path).name == "two.py":
                    prep_done = True
                    raise OSError("fail on two.py")
                return orig_replace(src_path, dst_path)

            def mutate_one_while_creating_rollback_temp(
                target_path, payload, expected_sha256, mode, *, temp_tracker=None
            ):
                tmp = orig_create_tmp(
                    target_path, payload, expected_sha256, mode, temp_tracker=temp_tracker
                )
                if prep_done and Path(target_path).name == "one.py":
                    # External change happens AFTER initial recovery hash check & rollback temp creation,
                    # right before rollback os.replace runs.
                    (root / "one.py").write_bytes(b"EXTERNAL_DURING_ROLLBACK_PREP\n")
                return tmp

            with (
                patch("devpilot.repository.patches.os.replace", side_effect=fail_second_replace),
                patch.object(
                    patches_mod,
                    "_create_verified_temp_file",
                    side_effect=mutate_one_while_creating_rollback_temp,
                ),
            ):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "rbrecheck1", changes)

            self.assertEqual(ctx.exception.status, "failed_rollback_incomplete")
            self.assertFalse(ctx.exception.rollback_succeeded)
            self.assertEqual(ctx.exception.restored_files, ())
            self.assertEqual(ctx.exception.uncertain_files, ("one.py",))
            self.assertEqual((root / "one.py").read_bytes(), b"EXTERNAL_DURING_ROLLBACK_PREP\n")
            self.assertEqual([p for p in root.iterdir() if p.name.startswith(".devpilot_tmp_")], [])

    def test_stale_pre_replace_abort_reports_leftover_temp_path_on_cleanup_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_bytes(b"a = 1\n")
            changes = build_changeset_changes(
                root,
                [EditOperation("a.py", "a = 1", "a = 2", "Edit a")],
            )

            from devpilot.repository import patches as patches_mod

            orig_verify = patches_mod._verify_target_before_replace

            def make_stale_in_final_check(repo_root_arg, change_arg):
                (root / "a.py").write_bytes(b"a = 999\n")
                return orig_verify(repo_root_arg, change_arg)

            with (
                patch.object(
                    patches_mod,
                    "_verify_target_before_replace",
                    side_effect=make_stale_in_final_check,
                ),
                patch.object(Path, "unlink", side_effect=OSError("locked temp")),
            ):
                with self.assertRaises(StaleProposalError) as ctx:
                    apply_proposed_changes(root, "staleleft1", changes)

            self.assertEqual(len(ctx.exception.leftover_temp_files), 1)
            self.assertIn(".devpilot_tmp_", ctx.exception.leftover_temp_files[0])
            self.assertEqual((root / "a.py").read_bytes(), b"a = 999\n")
            for p in root.iterdir():
                if p.name.startswith(".devpilot_tmp_"):
                    os.unlink(p)

    def test_rollback_temp_cleanup_failure_reports_exact_leftover_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")
            changes = build_changeset_changes(
                root,
                [
                    EditOperation("one.py", "v1 = 1", "v1 = 2", "Edit 1"),
                    EditOperation("two.py", "v2 = 1", "v2 = 2", "Edit 2"),
                ],
            )

            orig_replace = os.replace
            orig_unlink = Path.unlink
            calls = 0

            def fail_two_and_rollback_one(src_path, dst_path):
                nonlocal calls
                calls += 1
                if calls >= 2:
                    raise OSError("replace failed")
                return orig_replace(src_path, dst_path)

            def fail_rollback_unlink(path_self: Path, *args, **kwargs):
                if path_self.name.startswith(".devpilot_tmp_"):
                    raise OSError("cannot remove rollback temp")
                return orig_unlink(path_self, *args, **kwargs)

            with (
                patch("devpilot.repository.patches.os.replace", side_effect=fail_two_and_rollback_one),
                patch.object(Path, "unlink", fail_rollback_unlink),
            ):
                with self.assertRaises(PatchApplicationError) as ctx:
                    apply_proposed_changes(root, "rbleft1", changes)

            self.assertEqual(ctx.exception.status, "failed_rollback_incomplete")
            self.assertEqual(ctx.exception.uncertain_files, ("one.py",))
            # At least two.py's unused prep temp and one.py's rollback temp could not be unlinked.
            self.assertGreaterEqual(len(ctx.exception.leftover_temp_files), 2)
            for p in ctx.exception.leftover_temp_files:
                self.assertIn(".devpilot_tmp_", p)
            for p in root.iterdir():
                if p.name.startswith(".devpilot_tmp_"):
                    os.unlink(p)


if __name__ == "__main__":
    unittest.main()
