# DevPilot AMD Architecture

DevPilot AMD uses a modular package structure under `devpilot/` so provider clients, agent workflows, developer tools, and repository indexing remain cleanly decoupled.

## Module Responsibilities

- `devpilot/main.py`: Typer CLI entry point and command registration.
- `devpilot/config.py`: Loads and validates `AMD_TOKEN`, `AMD_BASE_URL`, and `AMD_MODEL` from process environment variables and optional `.env` files without exposing secrets.
- `devpilot/core/`: Core runtime orchestration (`chat.py` for session orchestration and slash commands; `conversation.py` for bounded in-memory history).
- `devpilot/providers/`: OpenAI-compatible LLM provider adapters (starting with AMD Token Lab, including streaming support).
- `devpilot/agents/`: Task-focused coding, debugging, review, and test-generation agents.
- `devpilot/tools/`: Safe developer tools (file inspection, test execution, diff helpers).
- `devpilot/repository/`: Codebase traversal, Git history/status analysis, and RAG indexing.
- `devpilot/utils/`: Shared terminal formatting and rendering helpers (`terminal.py`).
