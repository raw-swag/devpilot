"""In-memory session-scoped edit proposal lifecycle and explicit approval checks."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from devpilot.repository.patches import (
    DEFAULT_PATCH_LIMITS,
    PatchApplyResult,
    PatchLimits,
    PatchValidationError,
    ProposedFileChange,
    StaleProposalError,
    apply_proposed_changes,
    revalidate_proposed_change,
)


class ProposalError(RuntimeError):
    """Base error for edit proposal lifecycle operations."""


class ProposalExistsError(ProposalError):
    """Raised when attempting to create a new proposal while one is already pending."""


class ProposalNotFoundError(ProposalError):
    """Raised when no matching pending proposal exists."""


class ProposalConfirmationError(ProposalError):
    """Raised when explicit proposal confirmation fails or is cancelled."""


@dataclass(frozen=True)
class PendingProposal:
    """In-memory validated code-edit proposal awaiting explicit user approval."""

    proposal_id: str
    repo_root: Path
    model: str
    instruction: str
    summary: str
    notes: tuple[str, ...]
    changes: tuple[ProposedFileChange, ...]
    created_at: datetime

    @property
    def target_paths(self) -> tuple[str, ...]:
        """Return target relative paths covered by this proposal."""
        return tuple(change.relative_path for change in self.changes)

    @property
    def total_operations(self) -> int:
        """Return total number of replacement operations in this proposal."""
        return sum(len(change.operations) for change in self.changes)

    @property
    def total_added_lines(self) -> int:
        """Return total added lines across all proposed file changes."""
        return sum(change.added_lines for change in self.changes)

    @property
    def total_removed_lines(self) -> int:
        """Return total removed lines across all proposed file changes."""
        return sum(change.removed_lines for change in self.changes)

    @property
    def expected_confirmation(self) -> str:
        """Return the exact confirmation phrase required to apply this proposal."""
        return f"APPLY {self.proposal_id}"


def generate_proposal_id() -> str:
    """Generate a short, non-predictable proposal identifier for explicit approval."""
    return secrets.token_hex(4)


class ProposalManager:
    """Manages a single in-memory pending edit proposal per chat session."""

    def __init__(self) -> None:
        self._pending: Optional[PendingProposal] = None
        self._invalidated_ids: set[str] = set()

    @property
    def pending(self) -> Optional[PendingProposal]:
        """Return the active pending proposal, if any."""
        return self._pending

    @property
    def has_pending(self) -> bool:
        """Return True if an unapplied proposal is currently pending."""
        return self._pending is not None

    def set_pending(self, proposal: PendingProposal) -> None:
        """Store a newly validated proposal in memory if none is currently pending."""
        if self._pending is not None:
            raise ProposalExistsError(
                f"A pending proposal ({self._pending.proposal_id}) already exists for "
                f"{', '.join(self._pending.target_paths)}. Use /diff, /apply {self._pending.proposal_id}, "
                "or /discard first."
            )
        if proposal.proposal_id in self._invalidated_ids:
            raise ProposalError("Cannot reuse an invalidated proposal ID.")
        self._pending = proposal

    def require_pending(self) -> PendingProposal:
        """Return the active pending proposal or raise ProposalNotFoundError."""
        if self._pending is None:
            raise ProposalNotFoundError(
                "No pending edit proposal. Use /edit <instruction> to create one."
            )
        return self._pending

    def get_matching_pending(self, proposal_id: str) -> PendingProposal:
        """Return the pending proposal only if proposal_id matches exactly."""
        cleaned_id = proposal_id.strip()
        if not cleaned_id:
            raise ProposalNotFoundError("Proposal ID is required. Usage: /apply PROPOSAL_ID")

        if cleaned_id in self._invalidated_ids and (
            self._pending is None or self._pending.proposal_id != cleaned_id
        ):
            raise ProposalNotFoundError(
                f"Proposal '{cleaned_id}' is no longer active (already applied, discarded, or invalidated)."
            )

        pending = self.require_pending()
        if pending.proposal_id != cleaned_id:
            raise ProposalNotFoundError(
                f"Proposal ID '{cleaned_id}' does not match active pending proposal "
                f"'{pending.proposal_id}'."
            )
        return pending

    def verify_confirmation(self, proposal_id: str, user_confirmation: str) -> bool:
        """Verify that user_confirmation exactly matches 'APPLY <proposal_id>'."""
        pending = self.get_matching_pending(proposal_id)
        normalized_input = user_confirmation.rstrip("\r\n")
        return normalized_input == pending.expected_confirmation

    def check_validation_status(
        self,
        *,
        limits: PatchLimits = DEFAULT_PATCH_LIMITS,
    ) -> tuple[bool, str]:
        """Run read-only validation of the pending proposal against current disk state."""
        pending = self.require_pending()
        try:
            for change in pending.changes:
                revalidate_proposed_change(pending.repo_root, change, limits=limits)
        except StaleProposalError as exc:
            return False, f"STALE: {exc}"
        except PatchValidationError as exc:
            return False, f"INVALID: {exc}"
        return True, "Valid (unapplied; ready for explicit /apply)"

    def apply_pending(
        self,
        proposal_id: str,
        user_confirmation: str,
        *,
        limits: PatchLimits = DEFAULT_PATCH_LIMITS,
    ) -> PatchApplyResult:
        """Apply the exact pending proposal only after exact confirmation and revalidation."""
        pending = self.get_matching_pending(proposal_id)
        if not self.verify_confirmation(pending.proposal_id, user_confirmation):
            raise ProposalConfirmationError(
                f"Confirmation did not match '{pending.expected_confirmation}'. "
                "Apply cancelled; no files were modified."
            )

        try:
            result = apply_proposed_changes(
                pending.repo_root,
                pending.proposal_id,
                pending.changes,
                limits=limits,
            )
        except StaleProposalError:
            self._invalidated_ids.add(pending.proposal_id)
            self._pending = None
            raise

        self._invalidated_ids.add(pending.proposal_id)
        self._pending = None
        return result

    def discard(self) -> PendingProposal:
        """Discard the active pending proposal without modifying any files."""
        pending = self.require_pending()
        self._invalidated_ids.add(pending.proposal_id)
        self._pending = None
        return pending


def build_pending_proposal(
    *,
    repo_root: Path,
    model: str,
    instruction: str,
    summary: str,
    notes: tuple[str, ...],
    changes: tuple[ProposedFileChange, ...],
    proposal_id: Optional[str] = None,
) -> PendingProposal:
    """Construct a PendingProposal with UTC timestamp and fresh ID."""
    return PendingProposal(
        proposal_id=proposal_id or generate_proposal_id(),
        repo_root=repo_root.resolve(strict=True),
        model=model,
        instruction=instruction,
        summary=summary,
        notes=notes,
        changes=changes,
        created_at=datetime.now(timezone.utc),
    )
