"""
Integration tests: the real server file, started as its own process and used
through an MCP client over stdin/stdout, the way Claude Code runs it.
"""
import json
import subprocess
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

SERVER = Path(__file__).resolve().parent.parent / "mcp_server" / "financial_calculator.py"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """One connection, started outside the project folder: discover the tools, then make every call."""
    calls = {
        "growth": ("calculate_growth", {"previous": 100, "current": 125}),
        "decline": ("calculate_growth", {"previous": 100, "current": 80}),
        "flat": ("calculate_growth", {"previous": 100, "current": 100}),
        "zero": ("calculate_growth", {"previous": 0, "current": 100}),
        "invalid": ("calculate_growth", {"previous": "abc", "current": 100}),
        "extra": ("calculate_growth", {"previous": 100, "current": 125, "unit": "millions"}),
        "unknown tool": ("read_file", {"path": ".env"}),
        "after errors": ("calculate_growth", {"previous": "368.1", "current": "412.6"}),
    }

    async def run():
        params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], cwd=tmp_path_factory.mktemp("elsewhere"))
        with anyio.fail_after(60):
            async with Client(params) as client:
                tools = (await client.list_tools()).tools
                return client.server_info.name, tools, {k: await client.call_tool(*c) for k, c in calls.items()}
    return anyio.run(run)


def test_client_discovers_only_the_calculator(session):
    name, tools, _ = session
    assert name == "financial-calculator" and [t.name for t in tools] == ["calculate_growth"]


@pytest.mark.parametrize("case, percent, direction", [
    ("growth", "25.00", "growth"), ("decline", "-20.00", "decline"), ("flat", "0.00", "no change"),
    ("after errors", "12.09", "growth"),
])
def test_client_gets_exact_results(session, case, percent, direction):
    result = session[2][case]
    assert not result.is_error
    assert (result.structured_content["growth_percent"], result.structured_content["direction"]) == (percent, direction)


@pytest.mark.parametrize("case, reason", [
    ("zero", "is zero"), ("invalid", "valid decimal"), ("extra", "unit"), ("unknown tool", "Unknown tool"),
])
def test_client_gets_controlled_errors(session, case, reason):
    result = session[2][case]
    assert result.is_error and result.structured_content is None and reason in result.content[0].text


def test_server_loads_no_documents_search_or_env_code():
    code = ("import runpy, sys; runpy.run_path(sys.argv[1], run_name='loaded'); "
            "print(*sorted(m for m in sys.modules if m.split('.')[0] in "
            "('rag', 'app', 'security', 'evaluation', 'dotenv', 'anthropic', 'streamlit', 'sentence_transformers')))")
    out = subprocess.run([sys.executable, "-c", code, str(SERVER)], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.split() == ["rag", "rag.growth"]


def test_stdout_carries_only_protocol_messages():
    hello = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}
    with subprocess.Popen([sys.executable, str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True) as process:
        process.stdin.write(json.dumps(hello) + "\n")
        process.stdin.flush()
        first = process.stdout.readline()
        rest, _ = process.communicate(timeout=30)  # closing stdin must end the server
    assert json.loads(first)["result"]["serverInfo"]["name"] == "financial-calculator"
    assert rest == "" and process.returncode == 0
