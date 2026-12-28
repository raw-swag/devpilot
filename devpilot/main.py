"""Command-line entry point for DevPilot AMD."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.text import Text

from devpilot import __app_name__, __display_name__, __version__
from devpilot.config import ConfigurationError, load_settings
from devpilot.core import (
    ChatSession,
    ModelValidationError,
    SlashCommand,
    parse_slash_command,
)
from devpilot.providers import AMDTokenLabProvider, ProviderError
from devpilot.utils import (
    render_error,
    render_help,
    render_history,
    render_info,
    render_models_table,
    render_welcome_banner,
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


def _handle_slash_command(
    command: SlashCommand,
    session: ChatSession,
    base_url: str,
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
        prefix_printed = False

        def handle_chunk(chunk: str) -> None:
            nonlocal prefix_printed
            if not prefix_printed:
                console.print("[bold green]DevPilot>[/bold green] ", end="")
                prefix_printed = True
            console.print(
                chunk,
                end="",
                markup=False,
                highlight=False,
                soft_wrap=True,
            )

        try:
            session.send_message(prompt, stream=True, on_chunk=handle_chunk)
            if prefix_printed:
                console.print()
        except KeyboardInterrupt:
            if prefix_printed:
                console.print()
            render_info(console, "Response interrupted.")
        except Exception:
            if prefix_printed:
                console.print()
            raise
        return

    with console.status("[bold green]Thinking...[/bold green]", spinner="dots"):
        reply = session.send_message(prompt, stream=False)

    line = Text()
    line.append("DevPilot> ", style="bold green")
    line.append(reply)
    console.print(line)


@app.command()
def chat(
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help="Stream assistant responses incrementally when supported.",
    ),
) -> None:
    """Start an interactive terminal chat session with AMD Token Lab."""
    try:
        settings = load_settings()
        provider = AMDTokenLabProvider(settings=settings)
    except (ConfigurationError, ProviderError) as exc:
        render_error(error_console, str(exc))
        raise typer.Exit(code=1) from exc

    session = ChatSession(provider=provider, active_model=settings.amd_model)
    render_welcome_banner(
        console,
        model=session.active_model,
        base_url=settings.amd_base_url,
        streaming=stream,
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
            )
            if not should_continue:
                break
            continue

        try:
            _run_chat_turn(session, raw_input, stream=stream)
        except (ProviderError, ValueError) as exc:
            render_error(error_console, str(exc))


def main() -> None:
    """Run the DevPilot AMD CLI application."""
    app()


if __name__ == "__main__":
    main()
