"""Command-line entry point for DevPilot AMD."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import typer
from rich.console import Console
from rich.text import Text

from devpilot import __app_name__, __display_name__, __version__
from devpilot.agents import prepare_review_package, run_review
from devpilot.config import (
    ConfigurationError,
    DEFAULT_REVIEW_TIMEOUT_SECONDS,
    load_settings,
)
from devpilot.core import (
    ChatSession,
    ModelValidationError,
    SlashCommand,
    parse_repo_subcommand,
    parse_slash_command,
)
from devpilot.providers import AMDTokenLabProvider, ProviderError
from devpilot.repository import (
    RepositoryContextService,
    RepositoryError,
    RepositoryRoot,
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
    render_check_list,
    render_check_result,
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


def _handle_slash_command(
    command: SlashCommand,
    session: ChatSession,
    base_url: str,
    repo_root: Optional[RepositoryRoot] = None,
    check_registry: Optional[CheckRegistry] = None,
    *,
    stream: bool = True,
    review_timeout: float = DEFAULT_REVIEW_TIMEOUT_SECONDS,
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
