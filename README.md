# DevPilot AMD

An open-source AI coding assistant powered by **AMD Token Lab**.

## Overview

DevPilot AMD is a modular developer assistant designed to bring AI-assisted coding, repository intelligence, and agentic engineering workflows to the terminal.

## Planned Capabilities

- AI coding chat
- Code explanation and debugging
- Repository understanding
- Automated code review
- Unit test generation
- Documentation generation
- Git analysis
- Multi-model support
- Agentic developer workflows
- Retrieval-augmented generation (RAG)

## Technology Stack

- **Language:** Python 3.10+ (verified on Python 3.13)
- **CLI Framework:** [Typer](https://typer.tiangolo.com/) & [Rich](https://rich.readthedocs.io/)
- **LLM Client:** [OpenAI Python SDK](https://github.com/openai/openai-python) (OpenAI-compatible endpoint for AMD Token Lab)
- **Configuration:** [python-dotenv](https://github.com/theskumar/python-dotenv)

## Project Structure

```text
DevPilotAMD/
├── devpilot/
│   ├── __init__.py       # Package metadata and version
│   ├── main.py           # Typer CLI entry point
│   ├── config.py         # Environment-based configuration
│   ├── core/             # Core orchestration and runtime services
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py       # Shared provider abstractions, models, and exceptions
│   │   └── amd.py        # AMD Token Lab OpenAI-compatible provider client
│   ├── agents/           # Specialized coding and review agents
│   ├── tools/            # Developer tools and command/file helpers
│   ├── repository/       # Repository indexing, git analysis, and RAG
│   └── utils/            # Shared utilities
├── tests/                # Unit and CLI tests
├── docs/                 # Architecture and developer documentation
├── .env.example          # Environment variable template
├── .gitignore
├── requirements.txt
├── pyproject.toml
└── README.md
```

See [docs/architecture.md](docs/architecture.md) for module responsibilities.

## Installation

1. Create or activate the existing Python virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies if setting up a fresh environment:

```powershell
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and populate your credentials:

```powershell
Copy-Item .env.example .env
```

Environment variables:

| Variable | Description | Default |
| --- | --- | --- |
| `AMD_TOKEN` | AMD Token Lab API key (required for AI features) | None |
| `AMD_BASE_URL` | AMD Token Lab OpenAI-compatible API base URL | `https://api.tokenlab.amd.com/v1` |
| `AMD_MODEL` | Target model ID (verify via Token Lab `/models` API before use) | `Qwen4-35B-A3B` |

Never commit `.env` or hardcode API keys in source files.

## AMD Token Lab Integration

DevPilot AMD connects to **AMD Token Lab** (`https://api.tokenlab.amd.com/v1`) through an OpenAI-compatible API client built on the official `openai` Python SDK (`Authorization: Bearer <AMD_TOKEN>`).

### Provider Architecture

- `devpilot/providers/base.py`: Defines `BaseProvider`, normalized data types (`ModelInfo`, `ChatMessage`, `ChatResponse`), and sanitized provider exceptions (`ProviderError`, `ProviderAuthError`, `ProviderTimeoutError`, `ProviderConnectionError`, `ProviderAPIError`).
- `devpilot/providers/amd.py`: Implements `AMDTokenLabProvider`, handling client initialization, configurable request timeouts, model discovery (`list_models()`), chat completions (`chat_completion()`), and error/secret redaction.

## Usage

Run the CLI directly via Python module execution (or `devpilot` once installed as a package):

```powershell
python -m devpilot.main --help
python -m devpilot.main version
python -m devpilot.main models
```

### Programmatic Provider Example

```python
from devpilot.providers import AMDTokenLabProvider, ChatMessage

provider = AMDTokenLabProvider()
models = provider.list_models()
response = provider.chat_completion(
    [ChatMessage(role="user", content="Hello from DevPilot AMD!")],
    model=models[0].id,
)
print(response.content)
```

Planned commands (not yet implemented):

- `devpilot chat`

## Running Tests

With `unittest`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or with `pytest` (when installed):

```powershell
pytest
```

## Current Implementation Status

- [x] Project directory and modular package layout
- [x] Environment-based configuration (`devpilot.config`) with secret redaction
- [x] Minimal Typer CLI foundation (`--help`, `version`)
- [x] AMD Token Lab provider integration (`devpilot.providers`)
- [x] Model discovery CLI command (`models`)
- [x] Unit test suite for configuration, provider, and CLI
- [ ] Interactive AI coding chat (`chat` command)
- [ ] Repository understanding, git analysis, tools, agents, and RAG
