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
│   ├── agents/
│   │   ├── __init__.py
│   │   └── review.py     # Advisory read-only AI code review workflow
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── policy.py     # Read-only check execution policy and validation
│   │   ├── registry.py   # Allowlist discovery for project-supported checks
│   │   └── runner.py     # Bounded, shell-free subprocess check runner
│   ├── repository/
│   │   ├── __init__.py
│   │   ├── safety.py     # Root validation, path confinement, secret/binary filters
│   │   ├── discovery.py  # Bounded file discovery and source reading
│   │   ├── search.py     # Literal text and lightweight symbol search
│   │   ├── git_ops.py    # Read-only Git status and diff inspection
│   │   └── context.py    # Repository context ranking and untrusted framing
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
| `AMD_REVIEW_TIMEOUT` | Per-request timeout in seconds for `/review` (`> 0` and `<= 300`; normal chat stays `30s`) | `90` |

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
| `/repo` | Show repository root, file counts, and Git summary |
| `/repo status` | Show read-only Git branch, working-tree status, and diff stats |
| `/repo files` | Show a bounded table of eligible discovered project files |
| `/repo search QUERY` | Search eligible files for literal text and common declarations |
| `/repo on` | Enable bounded local repository context for subsequent questions |
| `/repo off` | Disable repository context for subsequent questions |
| `/review` | Run an advisory, read-only AI code review of uncommitted Git changes |
| `/check` | List allowlisted local quality checks enabled for this repository |
| `/check CHECK_ID` | Explicitly run an allowlisted quality check (for example, `/check tests`) |
| `/exit` | Exit the chat session (also supports `Ctrl+C` and `EOF`) |

### Safe Repository Understanding (Read-Only)

DevPilot AMD defaults to inspecting the current working directory (resolving to the Git top-level directory when available, or staying strictly within the explicit `--repo PATH` directory). Repository context in chat is **off by default** and is only sent to AMD Token Lab when you explicitly enable `/repo on`.

```powershell
.\.venv\Scripts\python.exe -m devpilot.main chat --repo C:\path\to\project
```

#### Filtering, Bounds, & Security Boundaries

- **Exclusions:** Always skips `.git/`, `.venv/`, `venv/`, `node_modules/`, `__pycache__/`, `dist/`, `build/`, cache directories, `.gitignore` matches, symlinks/junctions escaping the root, binary files, and sensitive files (`.env`, `.env.*` except `.env.example`, `*.pem`, `*.key`, `id_rsa*`, `credentials.*`, `secrets.*`, and private key blocks).
- **Path confinement:** Rejects `../` traversal, external absolute paths, and symlink escapes.
- **Default limits (`RepositoryLimits`):** Up to `500` discovered files, `128 KB` per file, `200` lines / `12,000` chars per source excerpt, `25` search hits (`8,000` chars), `12,000` chars for Git output, and `16,000` chars total per prompt context.
- **Read-only Git:** Runs only fixed allowlisted Git subcommands (`shell=False`, `5.0s` timeout) with explicit `cwd` at the repository root and excludes secret/binary diffs.
- **Untrusted data framing:** Repository excerpts are injected per request inside explicit `[UNTRUSTED REPOSITORY REFERENCE DATA]` markers rather than stored in conversation history or elevated to system instructions.
- **Known limitations:** Search uses literal case-insensitive substring matching plus lightweight Python/JS/TS declaration regexes (not full AST/LSP resolution), and there is no persistent index, RAG vector store, file editing, or code execution yet.

#### Example Repository Workflow

```text
You> /repo
You> /repo status
You> /repo search load_settings
You> /repo on
You> Where is configuration loaded and how are secrets redacted?
You> /repo off
You> /exit
```

### Automated Code Review (`/review`) & Quality Checks (`/check`)

- **Read-only AI code review (`/review`):** Inspects staged and unstaged tracked Git diffs under the approved repository root, builds a bounded review prompt (up to `8,000` diff chars / `10,000` total context chars) framed as untrusted data, and sends it using a dedicated bounded per-request timeout (`AMD_REVIEW_TIMEOUT`, default `90s`, max `300s`, connect `10s`) while keeping ordinary chat requests at `30s`.
  - **What it inspects:** Tracked staged and unstaged diffs (excluding sensitive and binary files) plus brief supporting excerpts only when the diff itself is small (`< 3,000` chars).
  - **What it does not inspect:** Sensitive files (`.env`, keys, credentials), binary files, or untracked file contents (untracked file paths are listed separately).
  - **Advisory & incomplete-review guarantee:** Reviews may miss issues or produce false positives. DevPilot AMD never automatically applies patches, edits files, stages/commits changes, or runs `/check` as a side effect of `/review`. If `/review` times out or is interrupted mid-stream, the review is incomplete and must not be treated as a completed audit.
- **Allowlisted quality-check runner (`/check`):** Never executes arbitrary or model-generated shell commands (`shell=False`, fixed executable and argument arrays, `cwd` locked to the repository root, `60.0s` timeout, `12,000`-character output limit, no network/install/auto-fix commands).
  - **Enabled checks:** Discovered conservatively from the actual repository and Python environment:
    - `tests`: Enabled when `tests/test_*.py` exists (`python -m unittest discover -s tests -v`).
    - `pytest`: Enabled only if both configured (`pyproject.toml` `[tool.pytest...]` or `pytest.ini`) **and** `pytest` is installed in the active environment.
  - If no supported check is detected, `/check` reports that no allowlisted checks are enabled.

```text
You> /review
You> /check
You> /check tests
```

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
- [x] Safe read-only repository understanding (`/repo` inspection, search, Git status, and opt-in context)
- [x] Read-only AI code review (`/review`) and allowlisted quality-check runner (`/check`)
- [x] Offline unit and CLI test suite
- [ ] File editing, RAG/embeddings, and multi-step autonomous workflows
