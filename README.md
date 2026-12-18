# obsidian-harness

Obsidian Harness is a terminal assistant that can read Markdown notes and list
directories using OpenRouter or Ollama.

## Run

Use Python 3.10 or newer and `uv`. From the checkout, run `uv sync` to install
the project dependencies.

### OpenRouter

The default backend uses `openrouter/free` at `https://openrouter.ai/api/v1`.
Set `LLM_API_KEY` in your environment or in a `.env` file in the working
directory, then start the assistant. Environment variables override `.env`.

```sh
export LLM_API_KEY='your-api-key'
uv run python -m obsidian_harness
```

`OPENROUTER_API_KEY` remains supported for existing setups. Set `LLM_MODEL`
to choose a different model, or `LLM_API_URL` for another OpenAI-compatible
endpoint. A custom URL can be used without a key. At least one of the API key
or custom URL must be set before sending a prompt.

### Ollama

With Ollama running, choose an installed model that supports tool calling.
Local Ollama needs no API key. The CLI turns off the model's reasoning mode to
reduce response time for local tool calls.

```sh
OBSIDIAN_HARNESS_PROVIDER=ollama OLLAMA_MODEL=qwen3.5:4b uv run python -m obsidian_harness
```

The default endpoint is `http://127.0.0.1:11434/v1`. Set `OLLAMA_BASE_URL` to a
different OpenAI-compatible base URL ending in `/v1` if needed.

### Use the assistant

Try `Summarize /path/to/my-vault/notes/week.md` or `List the files in
/path/to/my-vault/notes`. Paths can be absolute or relative to the working
directory. Directory listings are shallow by default and can be requested
recursively. Type `exit` or press Ctrl+D to close the session.

The assistant keeps conversation history in memory for the session. It sends
prompts and any tool results, including requested file contents, to the selected
backend. It performs up to five rounds of tool calls per prompt.
If the model keeps requesting tools at that limit, the CLI prints `undefined`
and returns to the prompt. Request and file errors are printed to standard error
and end the session with a nonzero exit status.

## Test and type-check

```sh
uv run python -m unittest discover -s tests -vb
uv run ty check
```

The tests use local files and a local HTTP server and require no API key.
