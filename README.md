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
│   ├── core/
│   │   ├── __init__.py
│   │   ├── conversation.py  # In-memory session history and bounding
│   │   └── chat.py          # Chat orchestration, slash commands, model switching
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py       # Shared provider abstractions, models, and exceptions
│   │   └── amd.py        # AMD Token Lab OpenAI-compatible provider client
│   ├── agents/           # Specialized coding and review agents
│   ├── tools/            # Developer tools and command/file helpers
│   ├── repository/       # Repository indexing, git analysis, and RAG
│   └── utils/
│       ├── __init__.py
│       └── terminal.py   # Reusable Rich terminal rendering helpers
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
python -m devpilot.main chat
```

### Interactive Chat

Start an interactive session with the configured model (default: `Qwen4-35B-A3B`):

```powershell
.\.venv\Scripts\python.exe -m devpilot.main chat
```

Streaming responses are enabled by default using AMD Token Lab's OpenAI-compatible SSE stream (`stream=True`). To disable streaming and display a Rich spinner while waiting, pass `--no-stream`:

```powershell
.\.venv\Scripts\python.exe -m devpilot.main chat --no-stream
```

#### Slash Commands

| Command | Behavior |
| --- | --- |
| `/help` | Show available chat commands and usage |
| `/clear` | Clear conversation history while retaining the active model |
| `/model` | Show the active model and available verified models |
| `/model MODEL_ID` | Validate and switch to a model returned by AMD Token Lab |
| `/history` | Print the current session conversation transcript |
| `/exit` | Exit the chat session (also supports `Ctrl+C` and `EOF`) |

#### Conversation History & Limitations

- Session history is held in memory only for the duration of the CLI session (nothing is written to disk).
- A system instruction is preserved at the start of every request while user and assistant turns are kept in chronological order.
- To prevent unbounded context growth, visible history is capped at the most recent 20 messages (`DEFAULT_MAX_HISTORY_MESSAGES`), keeping user/assistant turn alignment intact.
- Model switching validates against models returned by AMD Token Lab's `/v1/models` endpoint (cached once per session).
- Current limitations: no persistent chat storage, repository indexing, RAG, code execution, file editing, or autonomous agents yet.

#### Example Terminal Session

```text
You> Explain what a Python dataclass frozen=True option does.
DevPilot> Setting frozen=True makes instances immutable after initialization...
You> /model
You> /history
You> /clear
You> /exit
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
- [x] AMD Token Lab provider integration (`devpilot.providers`, including streaming)
- [x] Model discovery CLI command (`models`)
- [x] Interactive AI coding chat (`chat` command with history, streaming, and slash commands)
- [x] Offline unit and CLI test suite
- [ ] Repository understanding, git analysis, tools, agents, and RAG
