"""
Тести pytest для Human-in-the-Loop (LangGraph interrupt/Command),
Cost Tracking та LocalTraceCollector.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import mcp_server
from src.cost_tracker import TokenUsage
from src.guardrails import ToolGuardrail
from src.tracing import LocalTraceCollector


def _build_minimal_hitl_graph():
    """Мінімальний LangGraph-граф для детермінованого тестування HITL interrupt/resume."""
    tool_guard = ToolGuardrail()

    def hitl_refund_node(state: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "action": "issue_refund",
            "order_id": state["order_id"],
            "amount_usd": state["amount_usd"],
            "reason": state["reason"],
        }
        decision = interrupt(payload)
        if not decision.get("approved"):
            return {"status": "rejected_by_human", "decision": decision}

        check = tool_guard.validate(
            "billing_agent",
            "issue_refund",
            {
                "order_id": state["order_id"],
                "amount": state["amount_usd"],
                "reason": state["reason"],
                "approved_by": decision["approved_by"],
            },
        )
        assert check.allowed is True
        tx = json.loads(mcp_server.issue_refund(**check.validated_args))
        return {"status": "processed", "transaction": tx, "decision": decision}

    builder = StateGraph(dict)
    builder.add_node("hitl_refund", hitl_refund_node)
    builder.add_edge(START, "hitl_refund")
    builder.add_edge("hitl_refund", END)
    return builder.compile(checkpointer=MemorySaver())


def test_hitl_interrupt_and_approve_executes_refund() -> None:
    graph = _build_minimal_hitl_graph()
    cfg = {"configurable": {"thread_id": "test-hitl-approve"}}

    paused = graph.invoke(
        {"order_id": "ORD-1001", "amount_usd": 1250.0, "reason": "Пошкоджений товар"},
        config=cfg,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["action"] == "issue_refund"

    resumed = graph.invoke(
        Command(resume={"approved": True, "approved_by": "operator_anna", "comment": "OK"}),
        config=cfg,
    )
    assert resumed["status"] == "processed"
    assert resumed["transaction"]["approved_by"] == "operator_anna"


def test_hitl_interrupt_and_reject_blocks_refund() -> None:
    graph = _build_minimal_hitl_graph()
    cfg = {"configurable": {"thread_id": "test-hitl-reject"}}

    paused = graph.invoke(
        {"order_id": "ORD-1001", "amount_usd": 1250.0, "reason": "Підозрілий запит"},
        config=cfg,
    )
    assert "__interrupt__" in paused

    resumed = graph.invoke(
        Command(resume={"approved": False, "approved_by": "operator_ivan", "comment": "Потрібне фото"}),
        config=cfg,
    )
    assert resumed["status"] == "rejected_by_human"
    assert "transaction" not in resumed


def test_cost_tracker_and_trace_collector_export(tmp_path: Path) -> None:
    usage = TokenUsage(model="gemini-3.5-flash-lite")
    usage.add_call(1000, 500, agent_name="supervisor")
    usage.tool_calls = 2
    assert usage.total_tokens == 1500
    assert usage.estimated_cost_usd > 0

    collector = LocalTraceCollector("LangGraph", "test-proj", "gemini-3.5-flash-lite")
    with collector.span("root", "chain"):
        collector.record_event("mcp_tool:get_order_details", "tool", outputs={"ok": True})

    out_file = collector.save_json(tmp_path / "trace.json", usage=usage)
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["span_count"] == 2
    assert saved["spans"][1]["parent_span_id"] == saved["spans"][0]["span_id"]
    assert saved["usage"]["total_tokens"] == 1500
