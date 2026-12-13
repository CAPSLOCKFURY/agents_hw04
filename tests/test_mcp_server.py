"""
Тести pytest для кастомного MCP-сервера (FastMCP, mcp_server.py).

Включають:
- модульні перевірки всіх 4 MCP tools (get_order_details, check_inventory,
  verify_return_policy, issue_refund);
- перевірку граничних випадків (невалідний формат, відсутнє замовлення, перевищення суми,
  заборона самопідтвердження агентом);
- інтеграційний тест через реальний MCP stdio-клієнт (list_tools + call_tool).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import mcp_server

SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "mcp_server.py")


# ---------------------------------------------------------------------------
# Модульні тести 4 MCP-інструментів
# ---------------------------------------------------------------------------


def test_get_order_details_returns_order_with_expected_fields() -> None:
    data = json.loads(mcp_server.get_order_details("ORD-1001"))
    assert data["order_id"] == "ORD-1001"
    assert data["status"] == "delivered"
    assert data["total_usd"] == 1250.0
    assert data["items"][0]["sku"] == "SKU-LAP-01"


def test_get_order_details_rejects_invalid_format_and_unknown_order() -> None:
    bad_fmt = json.loads(mcp_server.get_order_details("INVALID-1"))
    assert "error" in bad_fmt

    missing = json.loads(mcp_server.get_order_details("ORD-9999"))
    assert "error" in missing


def test_check_inventory_available_and_out_of_stock() -> None:
    available = json.loads(mcp_server.check_inventory("SKU-LAP-01"))
    assert available["available_for_replacement"] == 5
    assert available["warehouse"] == "Kyiv-Central"

    empty = json.loads(mcp_server.check_inventory("SKU-HDP-09"))
    assert empty["available_for_replacement"] == 0


def test_verify_return_policy_eligible_vs_high_risk() -> None:
    # ORD-1001: 6 днів після доставки, пошкодження, 0 попередніх повернень -> дозволено
    ok = json.loads(mcp_server.verify_return_policy("ORD-1001", "Пошкоджений екран при доставці"))
    assert ok["eligible"] is True
    assert ok["return_window_days"] == 30
    assert ok["requires_hitl_approval"] is True
    assert ok["fraud_risk_score"] < 0.7

    # ORD-1002: 45 днів після доставки, 4 попередні повернення -> відхилено / compliance review
    risky = json.loads(mcp_server.verify_return_policy("ORD-1002", "Не сподобався колір"))
    assert risky["eligible"] is False
    assert risky["fraud_risk_score"] >= 0.7


def test_issue_refund_enforces_hitl_approver_and_amount_bounds() -> None:
    # Спроба самопідтвердження агентом має бути відхилена
    rejected_ai = json.loads(
        mcp_server.issue_refund("ORD-1001", 1250.0, "damaged", approved_by="ai")
    )
    assert rejected_ai["status"] == "rejected"

    # Перевищення суми замовлення має бути відхилене
    rejected_amt = json.loads(
        mcp_server.issue_refund("ORD-1001", 5000.0, "damaged", approved_by="operator_anna")
    )
    assert rejected_amt["status"] == "rejected"

    # Валідне повернення із реальним оператором
    initial_len = len(mcp_server.REFUND_LEDGER)
    approved = json.loads(
        mcp_server.issue_refund("ORD-1001", 1250.0, "Пошкоджений екран", approved_by="operator_anna")
    )
    assert approved["status"] == "processed"
    assert approved["amount_usd"] == 1250.0
    assert approved["approved_by"] == "operator_anna"
    assert approved["transaction_id"].startswith("RFND-1001-")
    assert len(mcp_server.REFUND_LEDGER) == initial_len + 1


# ---------------------------------------------------------------------------
# Інтеграційний тест через реальний MCP stdio-протокол
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_server_stdio_lists_and_invokes_tools() -> None:
    params = StdioServerParameters(command=sys.executable, args=[SERVER_SCRIPT])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            listed = await session.list_tools()
            tool_names = {t.name for t in listed.tools}
            assert {
                "get_order_details",
                "check_inventory",
                "verify_return_policy",
                "issue_refund",
            }.issubset(tool_names)

            call_res = await session.call_tool("check_inventory", {"sku": "SKU-MON-04"})
            payload = json.loads(call_res.content[0].text)
            assert payload["sku"] == "SKU-MON-04"
            assert payload["available_for_replacement"] == 11
