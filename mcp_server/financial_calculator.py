"""
financial_calculator.py — a local MCP server with one tool, calculate_growth.

An MCP host such as Claude Code starts this file as a child process and talks
to it over stdin/stdout, so there is no network port. The only project code it
loads is rag/growth.py: no documents, no search, no .env.

HONEST LIMIT: unlike the in-app agent, nothing here checks where a figure came
from. A wrong number in gives a wrong answer out.

Never print() here: stdout carries the protocol messages.
"""

import sys
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools import Tool
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

# The host runs this file by its full path, so the project folder isn't importable yet.
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.append(ROOT)

from rag.growth import growth_between  # noqa: E402

# The same limits as the in-app agent's figures.
Amount = Annotated[Decimal, Field(allow_inf_nan=False, ge=-10**15, le=10**15, decimal_places=6)]


class Growth(BaseModel):
    """Amounts are text, so no digit is lost to floating point."""
    previous: str
    current: str
    change: str = Field(description="current minus previous, in the same unit as the inputs.")
    growth_percent: str = Field(description="Percentage change, rounded half up to 2 decimals. Negative for a decline.")
    direction: Literal["growth", "decline", "no change"]


def calculate_growth(
    previous: Annotated[Amount, Field(description="The earlier value, e.g. 100. Must be above zero. No commas or symbols.")],
    current: Annotated[Amount, Field(description="The later value, in the same unit and currency as previous.")],
) -> Growth:
    """Percentage growth from a previous value to a current value, in exact decimal arithmetic. Both values must be in the same unit and currency; nothing is converted."""
    result = growth_between(current, previous)
    if result["growth_percent"] is None:
        raise ToolError(result["note"])
    return Growth(previous=f"{previous:f}", current=f"{current:f}", **result)


def _strict_tool(fn) -> Tool:
    """
    fn as a tool that refuses inputs it doesn't know. The SDK drops them
    silently, so a call with unit="millions" would look as if the unit counted.
    """
    tool = Tool.from_function(fn, annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    tool.fn_metadata.arg_model.model_config["extra"] = "forbid"
    tool.fn_metadata.arg_model.model_rebuild(force=True)
    tool.parameters["additionalProperties"] = False
    return tool


server = MCPServer("financial-calculator", tools=[_strict_tool(calculate_growth)], log_level="WARNING")


if __name__ == "__main__":
    server.run()  # stdio is the default transport
