"""Offline tests for in-memory proposal lifecycle and explicit approval binding."""

from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from devpilot.core.proposals import (
    ProposalConfirmationError,
    ProposalExistsError,
    ProposalManager,
    ProposalNotFoundError,
    build_pending_proposal,
)
from devpilot.repository.patches import (
    EditOperation,
    PatchApplicationError,
    StaleProposalError,
    build_changeset_changes,
    build_proposed_file_change,
)


class TestProposalLifecycle(unittest.TestCase):
    """Verify in-memory pending proposal rules, exact confirmation, discard, and staleness."""

    def _create_proposal(self, root: Path, *, proposal_id: str = "abcd1234"):
        change = build_proposed_file_change(
            root,
            [EditOperation("app.py", "x = 1", "x = 2", "Increment x")],
        )
        return build_pending_proposal(
            repo_root=root,
            model="Qwen4-35B-A3B",
            instruction="Change x to 2",
            summary="Update x from 1 to 2",
            notes=("Single line edit",),
            changes=(change,),
            proposal_id=proposal_id,
        )

    def test_set_pending_blocks_silent_overwrite_and_discard_clears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")

            manager = ProposalManager()
            self.assertFalse(manager.has_pending)

            prop1 = self._create_proposal(root, proposal_id="1111aaaa")
            manager.set_pending(prop1)
            self.assertTrue(manager.has_pending)

            prop2 = self._create_proposal(root, proposal_id="2222bbbb")
            with self.assertRaises(ProposalExistsError):
                manager.set_pending(prop2)
            self.assertEqual(manager.pending.proposal_id, "1111aaaa")

            discarded = manager.discard()
            self.assertEqual(discarded.proposal_id, "1111aaaa")
            self.assertFalse(manager.has_pending)
            # File must remain untouched.
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "x = 1\n")

            with self.assertRaises(ProposalNotFoundError):
                manager.discard()

    def test_exact_id_and_confirmation_required_before_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "app.py"
            target.write_text("x = 1\n", encoding="utf-8")

            manager = ProposalManager()
            prop = self._create_proposal(root, proposal_id="deadbeef")
            manager.set_pending(prop)

            with self.assertRaises(ProposalNotFoundError):
                manager.apply_pending("wrongid1", "APPLY wrongid1")

            for bad_confirm in ("", "yes", "no", "APPLY", "apply deadbeef", "APPLY deadbeef extra"):
                with self.assertRaises(ProposalConfirmationError):
                    manager.apply_pending("deadbeef", bad_confirm)
                self.assertEqual(target.read_text(encoding="utf-8"), "x = 1\n")
                self.assertTrue(manager.has_pending)

            result = manager.apply_pending("deadbeef", "APPLY deadbeef")
            self.assertEqual(result.proposal_id, "deadbeef")
            self.assertEqual(target.read_text(encoding="utf-8"), "x = 2\n")
            self.assertFalse(manager.has_pending)

            # Reusing the same proposal ID after apply is rejected.
            with self.assertRaises(ProposalNotFoundError):
                manager.apply_pending("deadbeef", "APPLY deadbeef")

    def test_stale_proposal_rejected_and_invalidated_on_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "app.py"
            target.write_text("x = 1\n", encoding="utf-8")

            manager = ProposalManager()
            prop = self._create_proposal(root, proposal_id="cafe0001")
            manager.set_pending(prop)

            target.write_text("x = 100\n", encoding="utf-8")
            ok, status = manager.check_validation_status()
            self.assertFalse(ok)
            self.assertIn("STALE", status)

            with self.assertRaises(StaleProposalError):
                manager.apply_pending("cafe0001", "APPLY cafe0001")

            self.assertFalse(manager.has_pending)
            self.assertEqual(target.read_text(encoding="utf-8"), "x = 100\n")

    def test_multi_file_fingerprint_binding_and_whole_set_staleness(self) -> None:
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
            prop = build_pending_proposal(
                repo_root=root,
                model="Qwen4-35B-A3B",
                instruction="Update a and b",
                summary="Coordinated update",
                notes=(),
                changes=changes,
                proposal_id="multifp1",
            )
            self.assertTrue(prop.proposal_fingerprint)
            self.assertEqual(prop.file_count, 2)

            manager = ProposalManager()
            # Tampering with summary after fingerprint creation fails validation.
            tampered = replace(prop, summary="Tampered summary")
            manager.set_pending(tampered)
            ok, status = manager.check_validation_status()
            self.assertFalse(ok)
            self.assertIn("fingerprint mismatch", status)
            with self.assertRaises(StaleProposalError):
                manager.apply_pending("multifp1", "APPLY multifp1")
            self.assertFalse(manager.has_pending)
            self.assertEqual((root / "a.py").read_bytes(), b"a = 1\n")
            self.assertEqual((root / "b.py").read_bytes(), b"b = 1\n")

            # Modifying just one file in a multi-file proposal invalidates the whole set.
            prop2 = build_pending_proposal(
                repo_root=root,
                model="Qwen4-35B-A3B",
                instruction="Update a and b",
                summary="Coordinated update",
                notes=(),
                changes=changes,
                proposal_id="multifp2",
            )
            manager.set_pending(prop2)
            (root / "b.py").write_bytes(b"b = 999\n")
            with self.assertRaises(StaleProposalError):
                manager.apply_pending("multifp2", "APPLY multifp2")
            self.assertFalse(manager.has_pending)
            self.assertEqual((root / "a.py").read_bytes(), b"a = 1\n")
            self.assertEqual((root / "b.py").read_bytes(), b"b = 999\n")

    def test_interrupted_apply_invalidates_pending_proposal(self) -> None:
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
            prop = build_pending_proposal(
                repo_root=root,
                model="Qwen4-35B-A3B",
                instruction="Update a and b",
                summary="Coordinated update",
                notes=(),
                changes=changes,
                proposal_id="intrprop1",
            )
            manager = ProposalManager()
            manager.set_pending(prop)

            with patch("devpilot.repository.patches.os.replace", side_effect=KeyboardInterrupt):
                with self.assertRaises(PatchApplicationError) as ctx:
                    manager.apply_pending("intrprop1", "APPLY intrprop1")

            self.assertTrue(ctx.exception.interrupted)
            self.assertFalse(manager.has_pending)
            with self.assertRaises(ProposalNotFoundError):
                manager.apply_pending("intrprop1", "APPLY intrprop1")


if __name__ == "__main__":
    unittest.main()
