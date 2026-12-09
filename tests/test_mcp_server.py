"""The MCP server registers all 8 tools and serves the calculators."""

import pytest

from app.mcp_tools import server as mcp_server
from app.mcp_tools.client import mcp_text
from app.tools.calculators import EXPECTED_TOOL_NAMES


async def test_all_tools_registered_with_schemas():
    server = mcp_server.create_server()
    tools = await server.list_tools()
    assert {t.name for t in tools} == set(EXPECTED_TOOL_NAMES)
    dti = next(t for t in tools if t.name == "calculate_dti_ratio")
    assert set(dti.inputSchema["required"]) == {"monthly_debt", "monthly_income"}


async def test_calculator_call_over_mcp():
    server = mcp_server.create_server()
    result = await server.call_tool("calculate_ltv_ratio", {"loan_amount": 400000, "property_value": 515000})
    assert "LTV Ratio: 77.67% (Excellent)" in mcp_text(result)


async def test_retrieve_policies_uses_vectorstore(monkeypatch):
    monkeypatch.setattr(mcp_server, "retrieve_relevant_policies",
                        lambda query, vs, k: f"[Policy 1.1 Credit]\nmatched {query} k={k}")
    monkeypatch.setattr(mcp_server, "_vectorstore", lambda: object())
    server = mcp_server.create_server()
    result = await server.call_tool("retrieve_policies", {"query": "credit score"})
    assert "matched credit score" in mcp_text(result)


def test_server_refuses_to_start_without_index(test_settings):
    with pytest.raises(SystemExit) as err:
        mcp_server._check_ready(test_settings)
    assert "build_vectorstore.py" in str(err.value)
