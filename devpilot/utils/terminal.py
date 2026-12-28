"""Reusable Rich terminal rendering helpers for DevPilot AMD."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from devpilot import __display_name__, __version__
from devpilot.agents.review import ReviewPackage
from devpilot.core.proposals import PendingProposal
from devpilot.providers.base import ChatMessage, ModelInfo
from devpilot.repository.discovery import DiscoveryResult
from devpilot.repository.git_ops import GitStatusSummary
from devpilot.repository.patches import PatchApplyResult, format_changeset_diff
from devpilot.repository.safety import RepositoryRoot
from devpilot.repository.search import SearchResponse
from devpilot.tools.registry import CheckRegistry
from devpilot.tools.runner import CheckResult

_ANSI_ESCAPE_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]|\x1B\][^\x07]*\x07")
_UNSAFE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI escape sequences and unsafe control characters from untrusted text."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    return _UNSAFE_CTRL_RE.sub("", cleaned)


def render_welcome_banner(
    console: Console,
    *,
    model: str,
    base_url: str,
    streaming: bool,
    repo_root: Optional[Path] = None,
    repo_context_enabled: bool = False,
) -> None:
    """Render a concise welcome panel for interactive chat."""
    mode = "streaming" if streaming else "standard"
    body = Text()
    body.append("Model: ", style="bold")
    body.append(f"{model}\n", style="cyan")
    body.append("Endpoint: ", style="bold")
    body.append(f"{base_url} ({mode})\n", style="dim")
    if repo_root is not None:
        repo_state = "on" if repo_context_enabled else "off"
        body.append("Repository: ", style="bold")
        body.append(f"{repo_root} (context: {repo_state})\n", style="dim")
    body.append("Commands: ", style="bold")
    body.append(
        "/help, /model, /repo, /review, /edit, /diff, /apply, /discard, /check, /history, /clear, /exit",
        style="green",
    )

    console.print(
        Panel(
            body,
            title=f"[bold]{__display_name__} v{__version__}[/bold]",
            border_style="blue",
            expand=False,
        )
    )


def render_help(console: Console) -> None:
    """Render available interactive slash commands."""
    table = Table(title="Chat Commands")
    table.add_column("Command", style="cyan", no_wrap=True)
    table.add_column("Description")

    table.add_row("/help", "Show available commands and usage")
    table.add_row("/clear", "Clear session history while keeping the active model")
    table.add_row("/model", "Show the active model and available verified models")
    table.add_row("/model MODEL_ID", "Switch to a verified model returned by AMD Token Lab")
    table.add_row("/repo", "Show repository root, file counts, and Git summary")
    table.add_row("/repo status", "Show read-only Git branch, status, and diff stats")
    table.add_row("/repo files", "Show bounded summary of eligible project files")
    table.add_row("/repo search QUERY", "Search eligible files for text or symbols")
    table.add_row("/repo on | off", "Enable or disable repository context for chat turns")
    table.add_row("/review", "Advisory read-only AI code review of uncommitted Git changes")
    table.add_row("/edit INSTRUCTION", "Propose a locally validated code edit (does not write files)")
    table.add_row("/diff", "Preview the locally generated unified diff for the pending proposal")
    table.add_row("/apply PROPOSAL_ID", "Revalidate and apply the exact pending proposal after confirmation")
    table.add_row("/discard", "Discard the pending edit proposal without modifying any files")
    table.add_row("/check", "List allowlisted quality checks supported by this repository")
    table.add_row("/check CHECK_ID", "Explicitly run a single allowlisted quality check")
    table.add_row("/history", "Display the current session conversation history")
    table.add_row("/exit", "Exit the chat session (also supports Ctrl+C or EOF)")

    console.print(table)


def render_models_table(
    console: Console,
    models: Sequence[ModelInfo],
    *,
    active_model: str,
    base_url: str,
) -> None:
    """Render a Rich table of available models."""
    if not models:
        console.print(f"No models returned by AMD Token Lab ({base_url}).")
        return

    table = Table(title="AMD Token Lab Available Models")
    table.add_column("Model ID", style="cyan", no_wrap=True)
    table.add_column("Owned By", style="magenta")
    table.add_column("Active", style="green")

    for model in models:
        owner = model.owned_by or "-"
        is_active = "Yes" if model.id == active_model else ""
        table.add_row(model.id, owner, is_active)

    console.print(table)
    console.print(f"Total: {len(models)} model(s) from {base_url}")


def render_history(
    console: Console,
    messages: Sequence[ChatMessage],
    *,
    max_history_messages: int,
    truncated_count: int,
) -> None:
    """Render the visible session history safely as plain text."""
    if not messages:
        console.print("[dim]No messages in the current session yet.[/dim]")
        return

    if truncated_count > 0:
        console.print(
            f"[dim]Showing the latest {len(messages)} message(s) "
            f"(limit {max_history_messages}; {truncated_count} older message(s) trimmed).[/dim]"
        )

    for index, message in enumerate(messages, start=1):
        label = "You" if message.role == "user" else "DevPilot"
        style = "bold cyan" if message.role == "user" else "bold green"
        line = Text()
        line.append(f"[{index}] {label}: ", style=style)
        line.append(message.content)
        console.print(line)


def render_error(console: Console, message: str) -> None:
    """Render a sanitized error message without interpreting Rich markup inside it."""
    text = Text()
    text.append("Error: ", style="bold red")
    text.append(message)
    console.print(text)


def render_info(console: Console, message: str) -> None:
    """Render an informational status message."""
    text = Text()
    text.append(message, style="yellow")
    console.print(text)


def render_git_status(console: Console, git_summary: GitStatusSummary) -> None:
    """Render read-only Git branch, status, and diff summary safely."""
    if not git_summary.available:
        render_info(console, f"Git unavailable: {git_summary.error or 'not found'}")
        return
    if not git_summary.is_git_repo:
        render_info(console, git_summary.error or "Directory is not a Git repository.")
        return

    body = Text()
    body.append("Branch: ", style="bold")
    body.append(f"{git_summary.branch or 'unknown'}\n", style="cyan")
    body.append(
        f"Changed: {len(git_summary.changed_files)} | "
        f"Untracked: {len(git_summary.untracked_files)}\n"
    )
    if git_summary.changed_files:
        body.append("\nChanged files:\n", style="bold")
        for item in git_summary.changed_files[:25]:
            body.append(f"  {item}\n")
    if git_summary.untracked_files:
        body.append("\nUntracked files:\n", style="bold")
        for item in git_summary.untracked_files[:25]:
            body.append(f"  ?? {item}\n")
    if git_summary.diff_stat:
        body.append(f"\n{git_summary.diff_stat}\n")
    if not git_summary.changed_files and not git_summary.untracked_files:
        body.append("Working tree is clean.")

    console.print(Panel(body, title="[bold]Git Status (Read-Only)[/bold]", expand=False))


def render_repo_summary(
    console: Console,
    repo_root: RepositoryRoot,
    discovery: DiscoveryResult,
    git_summary: GitStatusSummary,
    *,
    context_enabled: bool,
) -> None:
    """Render repository root, file counts, Git state, and context toggle status."""
    body = Text()
    body.append("Root: ", style="bold")
    body.append(f"{repo_root.path}\n", style="cyan")
    body.append("Context in chat: ", style="bold")
    body.append("on\n" if context_enabled else "off (enable with /repo on)\n", style="green" if context_enabled else "yellow")
    body.append("Eligible files: ", style="bold")
    trunc = " (limit reached)" if discovery.truncated else ""
    body.append(f"{len(discovery.included_files)}{trunc} | Excluded: {discovery.excluded_count}\n")
    if git_summary.available and git_summary.is_git_repo:
        body.append("Git: ", style="bold")
        body.append(
            f"branch={git_summary.branch or 'unknown'}, "
            f"changed={len(git_summary.changed_files)}, "
            f"untracked={len(git_summary.untracked_files)}"
        )
    else:
        body.append("Git: ", style="bold")
        body.append(git_summary.error or "Not a Git repository")

    console.print(Panel(body, title="[bold]Repository Overview[/bold]", expand=False))


def render_repo_files(
    console: Console,
    discovery: DiscoveryResult,
    *,
    max_display: int = 50,
) -> None:
    """Render a bounded list of discovered eligible repository files."""
    if not discovery.included_files:
        render_info(console, "No eligible text files discovered under this repository.")
        return

    table = Table(title="Eligible Repository Files")
    table.add_column("Path", style="cyan")
    table.add_column("Size (bytes)", justify="right", style="magenta")

    for item in discovery.included_files[:max_display]:
        table.add_row(item.relative_path, str(item.size_bytes))

    console.print(table)
    shown = min(len(discovery.included_files), max_display)
    console.print(
        f"Showing {shown} of {len(discovery.included_files)} eligible file(s) "
        f"(excluded: {discovery.excluded_count})."
    )


def render_search_results(console: Console, response: SearchResponse) -> None:
    """Render bounded repository search results safely as plain text."""
    if not response.matches:
        render_info(
            console,
            f"No matches found for '{response.query}' across {response.searched_files} file(s).",
        )
        return

    for match in response.matches:
        header = Text()
        tag = " [symbol]" if match.is_symbol_match else ""
        header.append(f"{match.relative_path}:{match.line_number}{tag}", style="bold cyan")
        console.print(header)

        start_num = match.line_number - len(match.context_before)
        for offset, ctx in enumerate(match.context_before):
            line = Text()
            line.append(f"  {start_num + offset}: {ctx}", style="dim")
            console.print(line)

        hit = Text()
        hit.append(f"> {match.line_number}: {match.line_text}", style="bold green")
        console.print(hit)

        for offset, ctx in enumerate(match.context_after, start=1):
            line = Text()
            line.append(f"  {match.line_number + offset}: {ctx}", style="dim")
            console.print(line)

    trunc_note = " (truncated)" if response.truncated else ""
    console.print(
        f"Showing {len(response.matches)} of {response.total_matches_found} match(es) "
        f"across {response.searched_files} file(s){trunc_note}."
    )


def render_review_scope(console: Console, package: ReviewPackage) -> None:
    """Render bounded read-only review scope before displaying model findings."""
    git = package.git_summary
    body = Text()
    body.append("Repository: ", style="bold")
    body.append(f"{package.repo_root}\n", style="cyan")
    body.append("Branch: ", style="bold")
    body.append(f"{git.branch or 'unknown'} | Model: {package.model}\n")
    body.append("Tracked changed files: ", style="bold")
    body.append(f"{len(git.changed_files)}")
    if git.excluded_diff_files:
        body.append(f" ({len(git.excluded_diff_files)} excluded by security/binary filter)")
    body.append("\n")
    if package.safe_untracked_files or package.sensitive_untracked_count:
        body.append("Untracked files (not read/reviewed): ", style="bold")
        total_untracked = len(package.safe_untracked_files) + package.sensitive_untracked_count
        body.append(f"{total_untracked}\n")
    if package.truncated:
        body.append("Note: Diff or context was truncated to fit safety budget.\n", style="yellow")
    body.append("Mode: ", style="bold")
    body.append("Advisory read-only review (no files modified)", style="dim")

    console.print(Panel(body, title="[bold]Code Review Scope[/bold]", expand=False))


def render_check_list(console: Console, registry: CheckRegistry) -> None:
    """Render allowlisted quality checks available for the repository."""
    checks = registry.list_checks()
    if not checks:
        render_info(
            console,
            "No allowlisted quality checks are enabled for this repository.",
        )
        return

    table = Table(title="Allowlisted Quality Checks")
    table.add_column("Check ID", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("Command", style="green")
    table.add_column("Source", style="dim")

    for check in checks:
        table.add_row(
            check.check_id,
            check.description,
            check.command_display,
            check.source,
        )

    console.print(table)
    console.print("Usage: [cyan]/check CHECK_ID[/cyan]")


def render_check_result(console: Console, result: CheckResult) -> None:
    """Render bounded, sanitized quality-check execution output."""
    status_label = "PASSED" if result.succeeded else ("TIMED OUT" if result.timed_out else "FAILED")
    status_style = "bold green" if result.succeeded else "bold red"

    body = Text()
    body.append("Check: ", style="bold")
    body.append(f"{result.check_id} ({status_label})\n", style=status_style)
    body.append("Command: ", style="bold")
    body.append(f"{result.command_display}\n", style="cyan")
    body.append("Exit code: ", style="bold")
    body.append(f"{result.exit_code if result.exit_code is not None else 'N/A'} | ")
    body.append(f"Duration: {result.duration_seconds:.2f}s\n")

    if result.error:
        body.append("Error: ", style="bold red")
        body.append(f"{sanitize_terminal_text(result.error)}\n")

    if result.stdout:
        body.append("\nstdout:\n", style="bold")
        body.append(sanitize_terminal_text(result.stdout))
        body.append("\n")

    if result.stderr:
        body.append("\nstderr:\n", style="bold")
        body.append(sanitize_terminal_text(result.stderr))
        body.append("\n")

    if result.truncated:
        body.append("\nNote: Output was truncated to safety bounds.", style="yellow")

    console.print(Panel(body, title="[bold]Quality Check Result[/bold]", expand=False))


def render_edit_proposal_summary(console: Console, proposal: PendingProposal) -> None:
    """Render a sanitized summary of a newly validated, unapplied edit proposal."""
    body = Text()
    body.append("Proposal ID: ", style="bold")
    body.append(f"{sanitize_terminal_text(proposal.proposal_id)}\n", style="bold cyan")
    if proposal.proposal_fingerprint:
        body.append("Fingerprint: ", style="bold")
        body.append(f"{sanitize_terminal_text(proposal.proposal_fingerprint[:16])}\n", style="dim")
    body.append("Status: ", style="bold")
    body.append("Pending approval (NOT applied — no files modified)\n", style="yellow")
    body.append("Model: ", style="bold")
    body.append(f"{sanitize_terminal_text(proposal.model)}\n")
    body.append("Scope: ", style="bold")
    body.append(
        f"{proposal.file_count} file(s), {proposal.total_operations} operation(s), "
        f"+{proposal.total_added_lines} / -{proposal.total_removed_lines} lines, "
        f"{proposal.total_original_bytes} -> {proposal.total_proposed_bytes} bytes\n"
    )
    body.append("Summary: ", style="bold")
    body.append(f"{sanitize_terminal_text(proposal.summary)}\n")

    body.append("Target files:\n", style="bold")
    for change in proposal.changes:
        body.append(
            f"  - {sanitize_terminal_text(change.relative_path)} "
            f"(+{change.added_lines} / -{change.removed_lines}, "
            f"{change.integrity.size_bytes_before} -> {len(change.proposed_bytes)} bytes)\n",
            style="cyan",
        )
        for idx, op in enumerate(change.operations, start=1):
            body.append(
                f"      [{idx}] {sanitize_terminal_text(op.reason)}\n",
                style="dim",
            )

    if proposal.impact_report is not None:
        impact = proposal.impact_report
        body.append("Syntax validation: ", style="bold")
        body.append(f"{sanitize_terminal_text(impact.syntax_check.message)}\n")
        if impact.referenced_unmodified_files:
            body.append("Other files referencing searched symbols (unmodified): ", style="bold")
            body.append(
                ", ".join(sanitize_terminal_text(p) for p in impact.referenced_unmodified_files[:10])
                + "\n",
                style="yellow",
            )
        for lim in impact.limitations:
            body.append(f"  * {sanitize_terminal_text(lim)}\n", style="dim")

    for lim in proposal.context_limitations:
        body.append(f"  * {sanitize_terminal_text(lim)}\n", style="dim")

    if proposal.notes:
        body.append("Notes:\n", style="bold")
        for note in proposal.notes:
            body.append(f"  - {sanitize_terminal_text(note)}\n", style="dim")

    body.append("\nNext steps:\n", style="bold")
    body.append("  /diff", style="cyan")
    body.append("  (preview full unified diff)\n")
    body.append(f"  /apply {sanitize_terminal_text(proposal.proposal_id)}", style="green")
    body.append("  (explicit confirmation required for all files)\n")
    body.append("  /discard", style="yellow")
    body.append("  (cancel without modifying files)")

    console.print(Panel(body, title="[bold]Edit Proposal Created[/bold]", expand=False))


def render_diff_preview(
    console: Console,
    proposal: PendingProposal,
    *,
    validation_ok: bool,
    validation_status: str,
) -> None:
    """Render the locally generated multi-file unified diff safely without Rich markup injection."""
    header = Text()
    header.append("Proposal ID: ", style="bold")
    header.append(f"{sanitize_terminal_text(proposal.proposal_id)}\n", style="bold cyan")
    if proposal.proposal_fingerprint:
        header.append("Fingerprint: ", style="bold")
        header.append(f"{sanitize_terminal_text(proposal.proposal_fingerprint[:16])}\n", style="dim")
    header.append("Applied: ", style="bold")
    header.append("NO (preview only — no repository files have been modified)\n", style="yellow")
    header.append("Validation status: ", style="bold")
    header.append(
        f"{sanitize_terminal_text(validation_status)}\n",
        style="green" if validation_ok else "bold red",
    )
    header.append("Scope: ", style="bold")
    header.append(
        f"{proposal.file_count} file(s), {proposal.total_operations} operation(s), "
        f"+{proposal.total_added_lines} / -{proposal.total_removed_lines} lines, "
        f"{proposal.total_original_bytes} -> {proposal.total_proposed_bytes} bytes\n"
    )
    header.append("Summary: ", style="bold")
    header.append(f"{sanitize_terminal_text(proposal.summary)}\n")

    header.append("Per-file breakdown:\n", style="bold")
    for change in proposal.changes:
        header.append(
            f"  - {sanitize_terminal_text(change.relative_path)}: "
            f"+{change.added_lines} / -{change.removed_lines} lines, "
            f"{change.integrity.size_bytes_before} -> {len(change.proposed_bytes)} bytes\n",
            style="cyan",
        )

    if proposal.impact_report is not None:
        impact = proposal.impact_report
        header.append("Syntax validation: ", style="bold")
        header.append(f"{sanitize_terminal_text(impact.syntax_check.message)}\n")
        if impact.referenced_unmodified_files:
            header.append("Other files referencing searched symbols (unmodified): ", style="bold")
            header.append(
                ", ".join(sanitize_terminal_text(p) for p in impact.referenced_unmodified_files[:10])
                + "\n",
                style="yellow",
            )
        for lim in impact.limitations:
            header.append(f"  * {sanitize_terminal_text(lim)}\n", style="dim")

    for lim in proposal.context_limitations:
        header.append(f"  * {sanitize_terminal_text(lim)}\n", style="dim")

    console.print(Panel(header, title="[bold]Pending Diff Preview (Not Applied)[/bold]", expand=False))

    if not validation_ok:
        render_error(
            console,
            "Proposal validation failed; this proposal is NOT ready for application and will be rejected by /apply.",
        )

    combined_diff, diff_truncated, affected_files = format_changeset_diff(proposal.changes)
    safe_diff = sanitize_terminal_text(combined_diff)
    if not safe_diff:
        render_info(console, "No textual diff generated for this proposal.")
        return

    for raw_line in safe_diff.splitlines():
        line_text = Text()
        if raw_line.startswith("+++") or raw_line.startswith("---"):
            line_text.append(raw_line, style="bold")
        elif raw_line.startswith("@@"):
            line_text.append(raw_line, style="cyan")
        elif raw_line.startswith("+"):
            line_text.append(raw_line, style="green")
        elif raw_line.startswith("-"):
            line_text.append(raw_line, style="red")
        else:
            line_text.append(raw_line)
        console.print(line_text)

    if diff_truncated:
        affected_note = (
            f" Affected/omitted files: {', '.join(sanitize_terminal_text(f) for f in affected_files)}."
            if affected_files
            else ""
        )
        render_info(
            console,
            "Warning: Diff preview is incomplete because safety bounds were reached." + affected_note,
        )


def render_apply_confirmation_summary(console: Console, proposal: PendingProposal) -> None:
    """Render a concise pre-confirmation summary before prompting for exact approval."""
    body = Text()
    body.append("Proposal ID: ", style="bold")
    body.append(f"{sanitize_terminal_text(proposal.proposal_id)}\n", style="bold cyan")
    if proposal.proposal_fingerprint:
        body.append("Fingerprint: ", style="bold")
        body.append(f"{sanitize_terminal_text(proposal.proposal_fingerprint[:16])}\n", style="dim")
    body.append("Target files (", style="bold")
    body.append(f"{proposal.file_count} file(s)", style="bold")
    body.append("):\n", style="bold")
    for change in proposal.changes:
        body.append(
            f"  - {sanitize_terminal_text(change.relative_path)} "
            f"(+{change.added_lines} / -{change.removed_lines} lines)\n",
            style="cyan",
        )
    body.append("Aggregate changes: ", style="bold")
    body.append(
        f"{proposal.total_operations} operation(s), "
        f"+{proposal.total_added_lines} / -{proposal.total_removed_lines} lines, "
        f"{proposal.total_original_bytes} -> {proposal.total_proposed_bytes} bytes\n"
    )
    body.append("Summary: ", style="bold")
    body.append(f"{sanitize_terminal_text(proposal.summary)}\n")
    if proposal.file_count > 1:
        body.append(
            "Notice: This confirmation applies to ALL listed existing files as one change set "
            "(best-effort reverse-order rollback on failure; not a globally atomic OS commit).\n",
            style="yellow",
        )
    body.append("Required confirmation: ", style="bold")
    body.append(f"APPLY {sanitize_terminal_text(proposal.proposal_id)}", style="bold yellow")

    console.print(Panel(body, title="[bold]Confirm Edit Application[/bold]", expand=False))


def render_apply_result(console: Console, result: PatchApplyResult) -> None:
    """Render verified post-write application results and manual next steps."""
    body = Text()
    body.append("Applied Proposal: ", style="bold")
    body.append(f"{sanitize_terminal_text(result.proposal_id)} ({len(result.outcomes)} file(s))\n", style="bold green")
    for outcome in result.outcomes:
        body.append("Modified file: ", style="bold")
        body.append(f"{sanitize_terminal_text(outcome.relative_path)}\n", style="cyan")
        body.append("  Line delta: ", style="bold")
        body.append(f"+{outcome.added_lines} / -{outcome.removed_lines} lines | ")
        body.append(f"Size: {outcome.size_bytes_after} bytes\n")
        body.append("  SHA-256 verified: ", style="bold")
        body.append(f"{outcome.sha256_before[:12]} -> {outcome.sha256_after[:12]}\n", style="dim")

    if result.leftover_temp_files:
        body.append(
            "\nWarning: Leftover temporary file(s) could not be removed automatically "
            "(delete manually): ",
            style="bold red",
        )
        body.append(
            f"{', '.join(sanitize_terminal_text(p) for p in result.leftover_temp_files)}\n",
            style="red",
        )

    body.append(
        "\nVerification: No checks or Git commands were run automatically. "
        "Run /review or /check tests to verify your changes.",
        style="yellow",
    )
    console.print(Panel(body, title="[bold]Edit Applied & Verified[/bold]", expand=False))
