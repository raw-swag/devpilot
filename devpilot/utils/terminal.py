"""Reusable Rich terminal rendering helpers for DevPilot AMD."""

from __future__ import annotations

from typing import Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from devpilot import __display_name__, __version__
from devpilot.providers.base import ChatMessage, ModelInfo


def render_welcome_banner(
    console: Console,
    *,
    model: str,
    base_url: str,
    streaming: bool,
) -> None:
    """Render a concise welcome panel for interactive chat."""
    mode = "streaming" if streaming else "standard"
    body = Text()
    body.append("Model: ", style="bold")
    body.append(f"{model}\n", style="cyan")
    body.append("Endpoint: ", style="bold")
    body.append(f"{base_url} ({mode})\n", style="dim")
    body.append("Commands: ", style="bold")
    body.append("/help, /model, /history, /clear, /exit", style="green")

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
