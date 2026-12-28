# Obsidian Harness

Obsidian Harness is a terminal AI assistant for exploring local notes. It can read a file, list a directory, and use those results to answer questions. It does not require an Obsidian plugin or modify vault files.

## Quick start

Use Python 3.10 or newer and `uv`. Initialize a new database from the project directory by running both migrations once:

```sh
python - <<'PYCODE'
import os
import sqlite3
from pathlib import Path

data_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "obsidian"
data_dir.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(data_dir / "sessions.db") as connection:
    for name in ("initial_migration.sql", "create_session_name_column.sql"):
        connection.executescript((Path("obsidian_harness/migrations") / name).read_text())
PYCODE
```

For an existing database without the `name` column, run only `create_session_name_column.sql`. Do not run it again if the column already exists; the migration is not repeatable.

Then start the assistant:

```sh
uv sync
export LLM_API_KEY='your-openai-api-key'
uv run python -m obsidian_harness
```

Run the assistant from your workspace, then ask a question such as `Summarize notes/week.md` or `List the files in .`. Enter `exit` or press Ctrl+D to close the session.

## What it does

- Reads the full contents of a file with the `read_file` tool.
- Lists up to 100 files and directories with the `list_directory` tool, reporting when results are truncated. Listings are shallow unless the model requests `recursive: true`.
- Sends prompts and tool results to an LLM through the [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create), including requests for local function calls.
- Keeps conversation history in memory while the CLI is running, including response output items needed for follow-up requests. API requests use `store: false`.

The process working directory is the workspace root. Tools can access paths inside it, including absolute paths, but reject paths and symlinks that resolve outside it. The assistant does not write files.

## Configuration

Settings can be supplied as environment variables or in a `.env` file in the working directory. Environment variables take precedence.

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_API_KEY` | Bearer token for the API | None |
| `LLM_MODEL` | Model name sent to the API | `gpt-4.1-mini` |
| `LLM_API_URL` | Base URL of a Responses API compatible service, including `/v1` | `https://api.openai.com/v1` |
| `MAX_TURNS_PER_EXECUTION` | Maximum model requests per prompt; must be a positive integer | `30` |

Set `LLM_API_KEY` or `LLM_API_URL` before sending a prompt. A custom URL may be used without a key. The selected service must support `POST /responses` at that base URL, function tools, and the response output format. A chat completions only endpoint will not work.

## Runtime behavior and limits

The assistant sends the current conversation and any requested file contents or directory listings to the selected API. It makes up to `MAX_TURNS_PER_EXECUTION` response requests per prompt while handling tool calls. If the model still requests tools at that limit, the execution fails. Conversation history is lost when the process exits.

## Development

Run the test suite and type checker from the project directory:

```sh
uv run python -m pytest -q
uv run ty check
```

The tests use mocked API responses and require no API key. The CLI entry point is `obsidian_harness/__main__.py`; tool behavior is in `obsidian_harness/tools.py`.
