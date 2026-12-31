"""Unit tests for the financial calculator MCP server, through an in-memory MCP client."""
import anyio
import pytest
from mcp import Client

from mcp_server.financial_calculator import server


def call(arguments: dict, tool: str = "calculate_growth"):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)
    return anyio.run(run)


def tools():
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools
    return anyio.run(run)


@pytest.mark.parametrize("previous, current, change, percent, direction", [
    (100, 125, "25", "25.00", "growth"),
    (100, 80, "-20", "-20.00", "decline"),
    (100, 100, "0", "0.00", "no change"),
    ("368.1", "412.6", "44.5", "12.09", "growth"),
    (0.1, 0.3, "0.2", "200.00", "growth"),  # floats give 0.19999999999999998
])
def test_growth(previous, current, change, percent, direction):
    result = call({"previous": previous, "current": current})
    assert not result.is_error
    assert result.structured_content == {"previous": str(previous), "current": str(current), "change": change,
                                         "growth_percent": percent, "direction": direction}


@pytest.mark.parametrize("previous, reason", [(0, "is zero"), ("0.00", "is zero"), (-5, "is negative")])
def test_zero_or_negative_previous_value_is_a_controlled_error(previous, reason):
    result = call({"previous": previous, "current": 10})
    assert result.is_error and result.structured_content is None and reason in result.content[0].text


@pytest.mark.parametrize("field", ["previous", "current"])
@pytest.mark.parametrize("value", ["twelve", "", "1,284.0", "NaN", "Infinity", "-Infinity", "sNaN", float("nan"),
                                   float("inf"), None, True, [100], {"value": 100}, 10**16, "1e999999", "0.1234567"])
def test_invalid_number_is_a_controlled_error(field, value):
    result = call({"previous": 100, "current": 125, field: value})
    assert result.is_error and result.structured_content is None
    assert field in result.content[0].text and "Traceback" not in result.content[0].text


@pytest.mark.parametrize("arguments, missing", [({"previous": 100}, "current"), ({"current": 100}, "previous"), ({}, "current")])
def test_missing_value_is_a_controlled_error(arguments, missing):
    result = call(arguments)
    assert result.is_error and missing in result.content[0].text and "Field required" in result.content[0].text


def test_unknown_input_is_refused_not_ignored():
    result = call({"previous": 100, "current": 125, "unit": "millions"})
    assert result.is_error and "unit" in result.content[0].text


def test_unknown_tool_is_rejected():
    result = call({"command": "dir"}, tool="run_command")
    assert result.is_error and "Unknown tool" in result.content[0].text


def test_only_the_calculator_is_exposed_with_a_strict_schema():
    (tool,) = tools()
    assert tool.name == "calculate_growth" and tool.annotations.read_only_hint
    assert tool.input_schema["required"] == ["previous", "current"]
    assert set(tool.input_schema["properties"]) == {"previous", "current"}
    assert tool.input_schema["additionalProperties"] is False
    assert set(tool.output_schema["required"]) == {"previous", "current", "change", "growth_percent", "direction"}


def test_no_resources_or_prompts_are_exposed():
    async def run():
        async with Client(server) as client:
            return ((await client.list_resources()).resources, (await client.list_resource_templates()).resource_templates,
                    (await client.list_prompts()).prompts)
    assert anyio.run(run) == ([], [], [])
