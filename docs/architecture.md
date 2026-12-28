# DevPilot AMD Architecture

DevPilot AMD uses a modular package structure under `devpilot/` so provider clients, agent workflows, developer tools, and repository indexing remain cleanly decoupled.

## Module Responsibilities

- `devpilot/main.py`: Typer CLI entry point and command registration.
- `devpilot/config.py`: Loads and validates `AMD_TOKEN`, `AMD_BASE_URL`, `AMD_MODEL`, and bounded `AMD_REVIEW_TIMEOUT` from process environment variables and optional `.env` files without exposing secrets.
- `devpilot/core/`: Core runtime orchestration (`chat.py` for session orchestration and slash commands; `conversation.py` for bounded in-memory history; `proposals.py` for session-scoped pending edit proposals and exact `APPLY <id>` confirmation binding).
- `devpilot/providers/`: OpenAI-compatible LLM provider adapters (starting with AMD Token Lab, including streaming support and per-request timeout overrides).
- `devpilot/agents/`: Advisory, read-only code review workflow (`review.py`) grounded in bounded Git diffs with a dedicated bounded timeout, and structured JSON edit proposal generator (`edit.py`) that never writes to disk.
- `devpilot/tools/`: Conservative quality-check execution policy (`policy.py`), allowlist discovery (`registry.py`), and shell-free bounded subprocess runner (`runner.py`).
- `devpilot/repository/`: Read-only repository root validation (`safety.py`), bounded file discovery and source reading (`discovery.py`), literal/symbol search (`search.py`), allowlisted read-only Git inspection (`git_ops.py`), local patch validation/diffing/atomic application (`patches.py`), and ranked untrusted context packaging (`context.py`).
- `devpilot/utils/`: Shared terminal formatting and rendering helpers (`terminal.py`).
