# Architecture

Jig runs one agent turn. The caller owns the process, the tools, and the credentials.

## Data flow

```text
TurnInput + saved loop
        |
        v
  engineering graph
        |
        v
  host step: explore, spec, plan, execute, or verify
        |
        v
  SuperGlueCompleter and the caller's tools
        |
        v
  StreamPiece  -->  caller, during execute
        |
        v
  TurnOutcome reply and loop_state
```

## Who owns what

| Piece | Owner | Role |
| --- | --- | --- |
| `AgentSpec` | Caller | Prompt, tool policy, round budget, driver ids |
| `EngineDriver` | Caller | Lane id, budget, tool allowlist, extra prompt |
| `ToolRegistry` | Caller | The tools this process can run |
| `SuperGlueCompleter` | Caller | HTTP client, credentials, API mode |
| `WorkflowRegistry` | Caller | Chat plus any `plugin/name` workflow |
| `AgentRunner` | Jig | One turn |
| Provider HTTP | SuperGlue | The model call |

Jig has no server, sandbox, or built-in tool set.

## One turn

1. Read `loop_state`. `None`, or a loop whose stage is `accept`, starts a new request.
2. Run the engineering graph until it holds for the user or accepts.
3. For `explore`, `draft_spec`, `draft_plan`, `execute`, and `verify`, call the completer and the tools on `TurnInput`.
4. One driver uses that driver's tool list. Several drivers use the spec tool policy.
5. Stream `StreamPiece` only while execute runs.
6. Return `TurnOutcome`. `reply` is the user text. `loop_state` is the saved loop. `loop.brief` stays out of `reply` and out of the transcript.

A cancelled turn returns `TurnError::Cancelled`. A prompt that exceeds 256 KiB returns `TurnError::Prompt`.

## Prompt blocks

Stable blocks go in `PromptBlocks::cached`. The clock and other turn text go in `PromptBlocks::volatile`.

Disk rules stay with the caller. Pass their text to `PromptBuilder::build_with_rules`. The runner calls `PromptBuilder::build` and does not read rule files.

## Tool watch

`AgentRunner` sets `watch_tools` on the completion. The completer installs one hook pair named `jig-tool-watch`.

The hook emits a tool piece before the call and after the result. The same tool error twice cancels the turn. The `agents` tool name skips the watch.

## Credentials

`SuperGlueCompleter` stores provider credentials in `secrecy` types. `try_from_env` reads the process environment. `set_credentials` replaces them for the next call.

Error text from the completer drops bearer tokens and key-shaped strings. Do not log the key.
