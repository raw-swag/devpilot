"""Offline tests for in-memory proposal lifecycle and explicit approval binding."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from devpilot.core.proposals import (
    ProposalConfirmationError,
    ProposalExistsError,
    ProposalManager,
    ProposalNotFoundError,
    build_pending_proposal,
)
from devpilot.repository.patches import (
    EditOperation,
    StaleProposalError,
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


if __name__ == "__main__":
    unittest.main()
