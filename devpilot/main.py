"""Command-line entry point for DevPilot AMD."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import typer
from rich.console import Console
from rich.text import Text

from devpilot import __app_name__, __display_name__, __version__
from devpilot.agents import (
    EmptyEditProposalError,
    generate_edit_proposal,
    prepare_review_package,
    run_review,
)
from devpilot.config import (
    ConfigurationError,
    DEFAULT_EDIT_TIMEOUT_SECONDS,
    DEFAULT_REVIEW_TIMEOUT_SECONDS,
    load_settings,
)
from devpilot.core import (
    ChatSession,
    ModelValidationError,
    ProposalConfirmationError,
    ProposalError,
    ProposalExistsError,
    ProposalNotFoundError,
    SlashCommand,
    parse_repo_subcommand,
    parse_slash_command,
)
from devpilot.providers import AMDTokenLabProvider, ProviderError, ProviderTimeoutError
from devpilot.repository import (
    PatchApplicationError,
    PatchValidationError,
    RepositoryContextService,
    RepositoryError,
    RepositoryRoot,
    StaleProposalError,
    inspect_git_status,
    resolve_repository_root,
    search_repository,
)
from devpilot.tools import (
    CheckNotAllowedError,
    CheckPolicyError,
    CheckRegistry,
    discover_supported_checks,
    run_allowlisted_check,
)
from devpilot.utils import (
    render_apply_confirmation_summary,
    render_apply_result,
    render_check_list,
    render_check_result,
    render_diff_preview,
    render_edit_proposal_summary,
    render_error,
    render_git_status,
    render_help,
    render_history,
    render_info,
    render_models_table,
    render_repo_files,
    render_repo_summary,
    render_review_scope,
    render_search_results,
    render_welcome_banner,
    sanitize_terminal_text,
)

console = Console()
error_console = Console(stderr=True)

app = typer.Typer(
    name=__app_name__,
    help="DevPilot AMD — AI coding assistant powered by AMD Token Lab.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def cli() -> None:
    """DevPilot AMD CLI."""


@app.command()
def version() -> None:
    """Display the installed DevPilot AMD version."""
    console.print(f"{__display_name__} v{__version__}")


@app.command()
def models() -> None:
    """List available models from AMD Token Lab."""
    try:
        settings = load_settings()
        provider = AMDTokenLabProvider(settings=settings)
        available_models = provider.list_models()
    except (ConfigurationError, ProviderError) as exc:
        render_error(error_console, str(exc))
        raise typer.Exit(code=1) from exc

    render_models_table(
        console,
        available_models,
        active_model=settings.amd_model,
        base_url=settings.amd_base_url,
    )


def _handle_repo_command(
    arg: Optional[str],
    session: ChatSession,
    repo_root: Optional[RepositoryRoot],
) -> None:
    """Execute read-only /repo subcommands without invoking the LLM."""
    if session.repo_service is None or repo_root is None:
        render_error(error_console, "No repository is selected for this session.")
        return

    subcommand, remainder = parse_repo_subcommand(arg)

    if subcommand == "on":
        session.enable_repo_context()
        render_info(
            console,
            f"Repository context enabled for {repo_root.path}. "
            "Bounded local excerpts will be attached to subsequent prompts.",
        )
        return

    if subcommand == "off":
        session.disable_repo_context()
        render_info(console, "Repository context disabled.")
        return

    if subcommand == "summary":
        discovery = session.repo_service.discover()
        git_summary = inspect_git_status(
            repo_root.path,
            include_diff=False,
            limits=session.repo_service.limits,
        )
        render_repo_summary(
            console,
            repo_root,
            discovery,
            git_summary,
            context_enabled=session.repo_context_enabled,
        )
        return

    if subcommand == "status":
        git_summary = inspect_git_status(
            repo_root.path,
            include_diff=False,
            limits=session.repo_service.limits,
        )
        render_git_status(console, git_summary)
        return

    if subcommand == "files":
        discovery = session.repo_service.discover()
        render_repo_files(console, discovery)
        return

    if subcommand == "search":
        if not remainder:
            render_error(error_console, "Usage: /repo search QUERY")
            return
        try:
            results = search_repository(
                repo_root.path,
                remainder,
                limits=session.repo_service.limits,
            )
        except RepositoryError as exc:
            render_error(error_console, str(exc))
            return
        render_search_results(console, results)
        return

    render_error(
        error_console,
        f"Unknown /repo subcommand '{subcommand}'. "
        "Valid usage: /repo [status|files|search QUERY|on|off]",
    )


def _stream_sanitized_output(
    label: str,
    producer: Callable[[Callable[[str], None]], str],
    *,
    waiting_message: Optional[str] = None,
    incomplete_message: str = "Response interrupted before completion; partial output above is incomplete.",
) -> None:
    """Stream sanitized untrusted text chunks incrementally with safe Ctrl+C handling."""
    prefix_printed = False
    status = console.status(waiting_message, spinner="dots") if waiting_message else None
    if status is not None:
        status.start()

    def _stop_status() -> None:
        if status is not None:
            status.stop()

    def handle_chunk(chunk: str) -> None:
        nonlocal prefix_printed
        safe_chunk = sanitize_terminal_text(chunk)
        if not safe_chunk:
            return
        if not prefix_printed:
            _stop_status()
            console.print(f"[bold green]{label}>[/bold green] ", end="")
            prefix_printed = True
        console.print(
            safe_chunk,
            end="",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    try:
        producer(handle_chunk)
        if prefix_printed:
            console.print()
    except KeyboardInterrupt:
        _stop_status()
        if prefix_printed:
            console.print()
            render_info(console, incomplete_message)
        else:
            render_info(console, "Response interrupted before any output was received.")
    except Exception:
        _stop_status()
        if prefix_printed:
            console.print()
            render_info(console, incomplete_message)
        raise
    finally:
        _stop_status()


def _handle_review_command(
    session: ChatSession,
    repo_root: Optional[RepositoryRoot],
    *,
    stream: bool,
    review_timeout: float,
) -> None:
    """Execute read-only AI code review of uncommitted repository changes."""
    if session.repo_service is None or repo_root is None:
        render_error(error_console, "No repository is selected for this session.")
        return

    try:
        package = prepare_review_package(
            repo_root.path,
            session.active_model,
            limits=session.repo_service.limits,
        )
    except RepositoryError as exc:
        render_error(error_console, str(exc))
        return

    if not package.can_review:
        render_info(console, package.skip_reason or "Nothing to review.")
        if package.safe_untracked_files:
            console.print("Untracked files (not automatically reviewed):")
            for path in package.safe_untracked_files[:20]:
                line = Text("  - ")
                line.append(sanitize_terminal_text(path))
                console.print(line)
        return

    render_review_scope(console, package)

    try:
        if stream:
            _stream_sanitized_output(
                "Review",
                lambda on_chunk: run_review(
                    session.provider,
                    package,
                    stream=True,
                    timeout=review_timeout,
                    on_chunk=on_chunk,
                ),
                waiting_message="[bold green]Reviewing uncommitted changes...[/bold green]",
                incomplete_message=(
                    "Review did not complete; any partial output above is incomplete "
                    "and must not be treated as a finished review."
                ),
            )
            return

        with console.status("[bold green]Reviewing changes...[/bold green]", spinner="dots"):
            review_text = run_review(
                session.provider,
                package,
                stream=False,
                timeout=review_timeout,
            )

        line = Text()
        line.append("Review>\n", style="bold green")
        line.append(sanitize_terminal_text(review_text))
        console.print(line)
    except ProviderError as exc:
        render_error(error_console, str(exc))


def _handle_check_command(
    arg: Optional[str],
    repo_root: Optional[RepositoryRoot],
    check_registry: Optional[CheckRegistry],
) -> None:
    """List or explicitly execute an allowlisted local quality check."""
    if repo_root is None or check_registry is None:
        render_error(error_console, "No repository is selected for this session.")
        return

    if arg is None or not arg.strip():
        render_check_list(console, check_registry)
        return

    try:
        with console.status("[bold green]Running allowlisted check...[/bold green]", spinner="dots"):
            result = run_allowlisted_check(repo_root.path, check_registry, arg.strip())
    except (CheckNotAllowedError, CheckPolicyError, RepositoryError) as exc:
        render_error(error_console, str(exc))
        return

    render_check_result(console, result)


def _handle_edit_command(
    arg: Optional[str],
    session: ChatSession,
    repo_root: Optional[RepositoryRoot],
    *,
    edit_timeout: float = DEFAULT_EDIT_TIMEOUT_SECONDS,
) -> None:
    """Generate and locally validate a structured edit proposal without writing files."""
    if session.repo_service is None or repo_root is None:
        render_error(error_console, "No repository is selected for this session.")
        return

    if session.proposal_manager.has_pending:
        pending = session.proposal_manager.require_pending()
        render_error(
            error_console,
            f"Pending proposal '{pending.proposal_id}' already exists for "
            f"{', '.join(pending.target_paths)}. Inspect it with /diff, apply it with "
            f"/apply {pending.proposal_id}, or discard it with /discard first.",
        )
        return

    if arg is None or not arg.strip():
        render_error(error_console, "Usage: /edit INSTRUCTION")
        return

    try:
        with console.status("[bold green]Generating edit proposal...[/bold green]", spinner="dots"):
            proposal = generate_edit_proposal(
                session.provider,
                session.repo_service,
                model=session.active_model,
                instruction=arg,
                timeout=edit_timeout,
            )
    except EmptyEditProposalError as exc:
        render_info(
            console,
            "No edit proposal was created: "
            + sanitize_terminal_text(exc.summary or str(exc)),
        )
        for note in exc.notes:
            line = Text("  - ")
            line.append(sanitize_terminal_text(note))
            console.print(line)
        return
    except ProviderTimeoutError as exc:
        render_error(
            error_console,
            f"{sanitize_terminal_text(str(exc))} "
            f"(edit timeout: {edit_timeout:.1f}s via AMD_EDIT_TIMEOUT). "
            "Proposal generation did not complete; no proposal was created and no files were modified. "
            "Try narrowing the instruction or increasing AMD_EDIT_TIMEOUT (max 300s).",
        )
        return
    except (PatchValidationError, ProviderError, RepositoryError, ValueError) as exc:
        render_error(error_console, sanitize_terminal_text(str(exc)))
        return

    try:
        session.proposal_manager.set_pending(proposal)
    except ProposalExistsError as exc:
        render_error(error_console, sanitize_terminal_text(str(exc)))
        return

    render_edit_proposal_summary(console, proposal)


def _handle_diff_command(session: ChatSession) -> None:
    """Render the locally generated unified diff for the pending proposal (preview-only)."""
    try:
        pending = session.proposal_manager.require_pending()
    except ProposalNotFoundError as exc:
        render_info(console, str(exc))
        return

    validation_ok, validation_status = session.proposal_manager.check_validation_status()
    render_diff_preview(
        console,
        pending,
        validation_ok=validation_ok,
        validation_status=validation_status,
    )


def _handle_apply_command(
    arg: Optional[str],
    session: ChatSession,
    repo_root: Optional[RepositoryRoot],
) -> None:
    """Revalidate and apply the exact pending proposal after explicit ID confirmation."""
    if session.repo_service is None or repo_root is None:
        render_error(error_console, "No repository is selected for this session.")
        return

    if arg is None or not arg.strip():
        pending = session.proposal_manager.pending
        if pending is not None:
            render_error(
                error_console,
                f"Proposal ID is required. Usage: /apply {pending.proposal_id}",
            )
        else:
            render_error(error_console, "Usage: /apply PROPOSAL_ID")
        return

    try:
        pending = session.proposal_manager.get_matching_pending(arg.strip())
    except ProposalNotFoundError as exc:
        render_error(error_console, sanitize_terminal_text(str(exc)))
        return

    validation_ok, validation_status = session.proposal_manager.check_validation_status()
    if not validation_ok:
        # Invalidate stale/invalid proposal so it cannot be applied later.
        session.proposal_manager.discard()
        render_error(
            error_console,
            f"{sanitize_terminal_text(validation_status)} "
            "Pending proposal has been invalidated; run /edit to generate a fresh proposal.",
        )
        return

    render_apply_confirmation_summary(console, pending)
    try:
        confirmation = console.input(
            f"[bold yellow]Type 'APPLY {pending.proposal_id}' to confirm (anything else cancels): [/bold yellow]"
        )
    except (KeyboardInterrupt, EOFError):
        console.print()
        render_info(console, "Apply cancelled; no files were modified.")
        return

    try:
        result = session.proposal_manager.apply_pending(pending.proposal_id, confirmation)
    except KeyboardInterrupt:
        console.print()
        render_error(
            error_console,
            "Apply interrupted; pending proposal has been invalidated. "
            "Inspect repository files before retrying.",
        )
        return
    except ProposalConfirmationError as exc:
        render_info(console, sanitize_terminal_text(str(exc)))
        return
    except StaleProposalError as exc:
        leftover_note = (
            f" Leftover temporary file(s) could not be removed (delete manually): "
            f"{', '.join(sanitize_terminal_text(p) for p in exc.leftover_temp_files)}."
            if exc.leftover_temp_files
            else ""
        )
        render_error(
            error_console,
            f"{sanitize_terminal_text(str(exc))}{leftover_note} "
            "Pending proposal has been invalidated; run /edit to generate a fresh proposal.",
        )
        return
    except (PatchValidationError, ProposalError) as exc:
        render_error(error_console, sanitize_terminal_text(str(exc)))
        return
    except PatchApplicationError as exc:
        changed = ", ".join(exc.changed_files) if exc.changed_files else "none"
        restored = ", ".join(exc.restored_files) if exc.restored_files else "none"
        uncertain = ", ".join(exc.uncertain_files) if exc.uncertain_files else "none"
        if exc.status == "interrupted_before_write" and not exc.uncertain_files:
            rb_note = "Interrupted before modifying any original files."
        elif exc.status == "aborted_before_write" and not exc.uncertain_files:
            rb_note = "Aborted before modifying any original files."
        elif exc.rollback_succeeded and not exc.uncertain_files:
            prefix = "Interrupted after replacement began; " if exc.interrupted else ""
            rb_note = (
                f"{prefix}reverse-order rollback restored and verified original hashes for: {restored}."
            )
        else:
            prefix = "Interrupted after replacement began; " if exc.interrupted else ""
            rb_note = (
                f"{prefix}recovery was INCOMPLETE. Restored & verified: {restored}. "
                f"Uncertain files (not overwritten or rollback failed — inspect manually): {uncertain}."
            )
        leftover_note = (
            f" Leftover temporary files that could not be removed (delete manually): "
            f"{', '.join(sanitize_terminal_text(p) for p in exc.leftover_temp_files)}."
            if exc.leftover_temp_files
            else ""
        )
        render_error(
            error_console,
            f"{sanitize_terminal_text(str(exc))} Replaced/changed by transaction: {changed}. "
            f"{rb_note}{leftover_note} Pending proposal has been invalidated.",
        )
        return

    render_apply_result(console, result)


def _handle_discard_command(session: ChatSession) -> None:
    """Discard the pending edit proposal without modifying any repository files."""
    try:
        discarded = session.proposal_manager.discard()
    except ProposalNotFoundError:
        render_info(console, "No pending edit proposal to discard.")
        return

    render_info(
        console,
        f"Discarded pending proposal {discarded.proposal_id} "
        f"({', '.join(discarded.target_paths)}). No files were modified.",
    )


def _handle_slash_command(
    command: SlashCommand,
    session: ChatSession,
    base_url: str,
    repo_root: Optional[RepositoryRoot] = None,
    check_registry: Optional[CheckRegistry] = None,
    *,
    stream: bool = True,
    review_timeout: float = DEFAULT_REVIEW_TIMEOUT_SECONDS,
    edit_timeout: float = DEFAULT_EDIT_TIMEOUT_SECONDS,
) -> bool:
    """Execute a terminal slash command. Return False when the session should exit."""
    if command.name in {"/exit", "/quit"}:
        render_info(console, "Exiting DevPilot AMD chat. Goodbye!")
        return False

    if command.name == "/help":
        render_help(console)
        return True

    if command.name == "/clear":
        session.clear_history()
        render_info(
            console,
            f"Conversation cleared. Active model remains {session.active_model}.",
        )
        return True

    if command.name == "/history":
        render_history(
            console,
            session.conversation.messages,
            max_history_messages=session.conversation.max_history_messages,
            truncated_count=session.conversation.truncated_count,
        )
        return True

    if command.name == "/repo":
        _handle_repo_command(command.arg, session, repo_root)
        return True

    if command.name == "/review":
        _handle_review_command(
            session,
            repo_root,
            stream=stream,
            review_timeout=review_timeout,
        )
        return True

    if command.name == "/check":
        _handle_check_command(command.arg, repo_root, check_registry)
        return True

    if command.name == "/edit":
        _handle_edit_command(command.arg, session, repo_root, edit_timeout=edit_timeout)
        return True

    if command.name == "/diff":
        _handle_diff_command(session)
        return True

    if command.name == "/apply":
        _handle_apply_command(command.arg, session, repo_root)
        return True

    if command.name == "/discard":
        _handle_discard_command(session)
        return True

    if command.name == "/model":
        if command.arg is None:
            console.print(f"Active model: [cyan]{session.active_model}[/cyan]")
            try:
                available = session.get_available_models()
            except ProviderError as exc:
                render_error(error_console, str(exc))
                return True
            render_models_table(
                console,
                available,
                active_model=session.active_model,
                base_url=base_url,
            )
            console.print("Usage: [cyan]/model MODEL_ID[/cyan]")
            return True

        try:
            switched = session.switch_model(command.arg)
        except (ModelValidationError, ProviderError) as exc:
            render_error(error_console, str(exc))
            return True

        render_info(console, f"Switched active model to {switched.id}.")
        return True

    render_error(
        error_console,
        f"Unknown command '{command.name}'. Type /help to see available commands.",
    )
    return True


def _run_chat_turn(session: ChatSession, prompt: str, *, stream: bool) -> None:
    """Send a user prompt and render the assistant response safely."""
    if stream:
        _stream_sanitized_output(
            "DevPilot",
            lambda on_chunk: session.send_message(prompt, stream=True, on_chunk=on_chunk),
        )
        return

    with console.status("[bold green]Thinking...[/bold green]", spinner="dots"):
        reply = session.send_message(prompt, stream=False)

    line = Text()
    line.append("DevPilot> ", style="bold green")
    line.append(sanitize_terminal_text(reply))
    console.print(line)


@app.command()
def chat(
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help="Stream assistant responses incrementally when supported.",
    ),
    repo: Optional[Path] = typer.Option(
        None,
        "--repo",
        help="Repository directory to inspect (defaults to current working directory).",
    ),
) -> None:
    """Start an interactive terminal chat session with AMD Token Lab."""
    try:
        settings = load_settings()
        provider = AMDTokenLabProvider(settings=settings)
        repo_root = resolve_repository_root(repo)
    except (ConfigurationError, ProviderError, RepositoryError) as exc:
        render_error(error_console, str(exc))
        raise typer.Exit(code=1) from exc

    repo_service = RepositoryContextService(repo_root.path)
    check_registry = discover_supported_checks(repo_root.path)
    session = ChatSession(
        provider=provider,
        active_model=settings.amd_model,
        repo_service=repo_service,
        repo_context_enabled=False,
    )
    render_welcome_banner(
        console,
        model=session.active_model,
        base_url=settings.amd_base_url,
        streaming=stream,
        repo_root=repo_root.path,
        repo_context_enabled=session.repo_context_enabled,
    )

    while True:
        try:
            raw_input = console.input("[bold cyan]You>[/bold cyan] ")
        except (KeyboardInterrupt, EOFError):
            console.print()
            render_info(console, "Exiting DevPilot AMD chat. Goodbye!")
            break

        if not raw_input.strip():
            continue

        command = parse_slash_command(raw_input)
        if command is not None:
            should_continue = _handle_slash_command(
                command,
                session,
                settings.amd_base_url,
                repo_root=repo_root,
                check_registry=check_registry,
                stream=stream,
                review_timeout=settings.amd_review_timeout,
                edit_timeout=settings.amd_edit_timeout,
            )
            if not should_continue:
                break
            continue

        try:
            _run_chat_turn(session, raw_input, stream=stream)
        except (ProviderError, RepositoryError, ValueError) as exc:
            render_error(error_console, str(exc))


def main() -> None:
    """Run the DevPilot AMD CLI application."""
    app()


if __name__ == "__main__":
    main()
