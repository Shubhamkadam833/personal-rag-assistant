# Financial calculator MCP server

A small local server that lets MCP apps, such as Claude Code, use this project's growth calculator. It offers one tool, `calculate_growth`, and nothing else.

## The terms

| Term | What it means here |
|---|---|
| **MCP** | Model Context Protocol: a shared way for AI apps to find and use tools, so a tool is written once and works in any of them. |
| **Host** | The app you use, such as Claude Code. |
| **Client** | The part inside the host that talks to one server. |
| **Server** | `mcp_server/financial_calculator.py`, the program that offers the tool. |
| **Tool discovery** | The client asks "what tools do you have?" (`tools/list`) and gets back names, descriptions and schemas. |
| **Tool schema** | The form a call must follow: which inputs exist, their types and limits. The model sees this, never the code. |
| **stdio transport** | The host starts the server as a child process. Requests go in on stdin and answers come out on stdout, so there is no network port. |
| **Tool execution** | The model asks for a call, the client sends it (`tools/call`), the server checks the inputs and runs the Python, and the result goes back to the model. |

## How it fits together

```
in-app agent (rag/agent_tools.py) ── checks document evidence ──┐
                                                                ├─► rag/growth.py (Decimal arithmetic)
MCP app ──stdio──► mcp_server/financial_calculator.py ──────────┘
```

The in-app tool accepts only figures found in a passage it retrieved, so it can't run without documents. The arithmetic was moved to `rag/growth.py`, and both callers use it.

## The tool

Inputs: `previous` and `current`, as numbers or plain numeric text, up to 10^15 either way with at most 6 decimals. Both must be in the same unit and currency; nothing is converted. For more than about 15 digits, send text, because JSON numbers can lose digits.

| previous | current | Result |
|---|---|---|
| 100 | 125 | change `25`, growth_percent `25.00`, direction `growth` |
| 100 | 80 | change `-20`, growth_percent `-20.00`, direction `decline` |
| 100 | 100 | change `0`, growth_percent `0.00`, direction `no change` |
| 0 | 100 | error: the previous value is zero |
| -5 | 100 | error: the previous value is negative |
| `abc`, NaN, infinity, missing | 100 | error naming the input |

Unknown inputs are refused. The SDK ignores them by default, so a call with `unit: "millions"` would have looked as if the unit counted.

## Set up in Claude Code (PowerShell)

Run from the project folder:

```powershell
.venv\Scripts\pip install -r requirements-mcp.txt

# Use "claude" if it is on your PATH; otherwise the copy inside the VS Code extension:
$claude = (Get-ChildItem "$HOME\.vscode\extensions\anthropic.claude-code-*-win32-x64\resources\native-binary\claude.exe" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName

& $claude mcp add --scope local financial-calculator -- "$PWD\.venv\Scripts\python.exe" "$PWD\mcp_server\financial_calculator.py"
& $claude mcp get financial-calculator      # should say: Connected
```

Local scope keeps the registration private to you and this project; nothing is added to the repository. Start a new chat afterwards, since servers load when a chat starts, then ask: *"Use the financial calculator: growth from 368.1 to 412.6"*.

To remove it: `& $claude mcp remove financial-calculator -s local`

**If pip fails on the `mcp` package page** with `InvalidChunkLength` (seen with antivirus HTTPS scanning), install the file directly; pip checks its SHA-256:

```powershell
.venv\Scripts\pip install "mcp @ https://files.pythonhosted.org/packages/d5/76/065b985741857b145f8b3bec92548f39ae1781d52f58e21c583c5a34ca46/mcp-2.4.1-py3-none-any.whl#sha256=172d0b4eca9ec477363d66482792d4f94fffed40d63983403bf4ed9d179f0681"
```

## Security

- One read-only tool. No files, databases, terminal commands or code execution are offered.
- The only project code loaded is `rag/growth.py`; `.env` is never read. A test checks this.
- No listening network port. The SDK installs web-server packages, but the stdio transport doesn't start one.
- Every input is checked before the calculation runs. Unexpected errors reach the client without their text.

## Limits

- **No source check.** The in-app agent confirms each figure appears in a document. This server can't, so a wrong number in gives a wrong answer out.
- **Only the server is restricted.** The host app keeps whatever file and terminal access it already has.
- **It is process separation, not a sandbox.** The server runs with your Windows account's rights.
- Refusing unknown inputs relies on SDK internals, so `mcp` is pinned and a test fails if an upgrade changes that.

## Tests

- `tests/test_growth.py`: the arithmetic.
- `tests/test_mcp_server.py`: the tool, its schema and its errors, through an in-memory MCP client.
- `tests/test_mcp_stdio.py`: the server as a real separate process: discovery, calls, unknown tools, and clean stdout.
