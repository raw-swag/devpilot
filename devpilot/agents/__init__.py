"""Specialized coding and review agents for DevPilot AMD."""

from __future__ import annotations

from devpilot.agents.edit import (
    DEFAULT_MAX_EDIT_CONTEXT_CHARS,
    EDIT_SYSTEM_PROMPT,
    EditContextPackage,
    EmptyEditProposalError,
    EditProposalParseError,
    MAX_EDIT_CHARS_PER_FILE,
    MAX_EDIT_CONTEXT_FILES,
    MAX_EDIT_INSTRUCTION_CHARS,
    MAX_EDIT_LINES_PER_FILE,
    ParsedEditProposal,
    build_edit_messages,
    build_edit_messages_from_context,
    gather_edit_context,
    generate_edit_proposal,
    parse_edit_proposal_response,
)
from devpilot.agents.review import (
    DEFAULT_MAX_REVIEW_CONTEXT_CHARS,
    DEFAULT_REVIEW_DIFF_CHARS,
    DEFAULT_SUPPORTING_CONTEXT_THRESHOLD,
    REVIEW_SYSTEM_PROMPT,
    ReviewPackage,
    build_review_messages,
    prepare_review_package,
    run_review,
)

__all__ = [
    "DEFAULT_MAX_EDIT_CONTEXT_CHARS",
    "DEFAULT_MAX_REVIEW_CONTEXT_CHARS",
    "DEFAULT_REVIEW_DIFF_CHARS",
    "DEFAULT_SUPPORTING_CONTEXT_THRESHOLD",
    "EDIT_SYSTEM_PROMPT",
    "EditContextPackage",
    "EditProposalParseError",
    "EmptyEditProposalError",
    "MAX_EDIT_CHARS_PER_FILE",
    "MAX_EDIT_CONTEXT_FILES",
    "MAX_EDIT_INSTRUCTION_CHARS",
    "MAX_EDIT_LINES_PER_FILE",
    "ParsedEditProposal",
    "REVIEW_SYSTEM_PROMPT",
    "ReviewPackage",
    "build_edit_messages",
    "build_edit_messages_from_context",
    "build_review_messages",
    "gather_edit_context",
    "generate_edit_proposal",
    "parse_edit_proposal_response",
    "prepare_review_package",
    "run_review",
]
