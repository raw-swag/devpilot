"""Command-line entry point for DevPilot AMD."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from devpilot import __app_name__, __display_name__, __version__
from devpilot.config import ConfigurationError, load_settings
from devpilot.providers import AMDTokenLabProvider, ProviderError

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
        error_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if not available_models:
        console.print(f"No models returned by AMD Token Lab ({settings.amd_base_url}).")
        return

    table = Table(title="AMD Token Lab Available Models")
    table.add_column("Model ID", style="cyan", no_wrap=True)
    table.add_column("Owned By", style="magenta")
    table.add_column("Configured Default", style="green")

    for model in available_models:
        owner = model.owned_by or "-"
        is_default = "Yes" if model.id == settings.amd_model else ""
        table.add_row(model.id, owner, is_default)

    console.print(table)
    console.print(
        f"Total: {len(available_models)} model(s) from {settings.amd_base_url}"
    )


def main() -> None:
    """Run the DevPilot AMD CLI application."""
    app()


if __name__ == "__main__":
    main()
