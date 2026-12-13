"""
Мультиагентна система (MAS) ShopGuard AI на базі LangGraph.

Архітектура (Supervisor + 3 спеціалізовані агенти):
- input_guard   : Input Guardrail (виявлення prompt injection до виклику LLM)
- supervisor    : Координатор, який керує handoff-переходами між агентами та фіналізує відповідь
- order_agent   : Спеціаліст із замовлень та складу (MCP: get_order_details, check_inventory)
- policy_agent  : Аналітик політики повернення та фрод-ризику (MCP: get_order_details, verify_return_policy)
- billing_agent : Виконавець фінансових повернень (MCP: issue_refund + HITL interrupt())
- output_guard  : Output Guardrail (маскування PII та секретів у фінальній відповіді)

Включає:
- інтеграцію з кастомним MCP-сервером (mcp_server.py) через `langchain-mcp-adapters`;
- багаторівневі guardrails (Input + Tool allowlist/Pydantic + Output PII redaction);
- справжній Human-in-the-Loop через `langgraph.types.interrupt` + `Command(resume=...)`;
- tracing (LangSmith + локальний JSON-трейс `traces/langgraph_trace.json`) та cost tracking.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from typing import Any, Callable, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.config import AppConfig, MCP_SERVER_PATH, TRACES_DIR, load_config
from src.cost_tracker import TokenUsage
from src.guardrails import InputGuardrail, OutputGuardrail, ToolGuardrail
from src.tracing import LangChainTraceCallback, LocalTraceCollector


# ---------------------------------------------------------------------------
# Допоміжні функції та типи стану графа
# ---------------------------------------------------------------------------


def extract_text(content: Any) -> str:
    """Коректно витягує текст із відповіді Gemini (рядок або список content-блоків)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def _normalize_mcp_output(raw: Any) -> str:
    """Приводить результат MCP-інструмента до зручного рядка JSON/тексту."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        texts = [
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in raw
        ]
        return "\n".join(texts)
    return json.dumps(raw, ensure_ascii=False)


class SupervisorDecision(BaseModel):
    """Структуроване рішення Supervisor щодо наступного handoff."""

    next_agent: Literal["order_agent", "policy_agent", "billing_agent", "FINISH"] = Field(
        description=(
            "Наступний агент для делегування завдання або FINISH, якщо всі необхідні "
            "перевірки виконано і можна формувати підсумкову відповідь."
        )
    )
    handoff_instruction: str = Field(
        description="Конкретне завдання для обраного агента або коротке обґрунтування завершення."
    )


class RefundProposal(BaseModel):
    """Структурована заявка від billing_agent перед HITL-підтвердженням."""

    should_refund: bool = Field(description="Чи потрібно оформлювати повернення коштів.")
    order_id: str = Field(default="", description="Ідентифікатор замовлення (ORD-XXXX).")
    amount_usd: float = Field(default=0.0, description="Сума повернення у USD.")
    reason: str = Field(default="", description="Причина повернення.")
    summary: str = Field(description="Коротке пояснення рішення білінг-агента.")


class MASState(TypedDict, total=False):
    """Спільний стан мультиагентного графа LangGraph."""

    user_query: str
    blocked: bool
    block_reason: str
    next_agent: str
    handoff_instruction: str
    completed_agents: list[str]
    step_count: int
    order_report: str
    policy_report: str
    billing_report: str
    refund_proposal: dict[str, Any]
    hitl_decision: dict[str, Any]
    raw_final_response: str
    final_response: str
    redacted_pii: dict[str, int]
    handoff_log: list[dict[str, str]]


# ---------------------------------------------------------------------------
# Побудова та запуск LangGraph MAS із MCP, Guardrails та HITL
# ---------------------------------------------------------------------------


def _build_llm(config: AppConfig) -> ChatGoogleGenerativeAI:
    """Створює клієнт Gemini через langchain-google-genai з ключем із .env."""
    return ChatGoogleGenerativeAI(
        model=config.gemini_model,
        google_api_key=config.gemini_api_key,
        max_retries=4,
    )


async def _load_mcp_tools_map() -> dict[str, Any]:
    """Підключається до кастомного MCP-сервера (mcp_server.py) через langchain-mcp-adapters."""
    client = MultiServerMCPClient(
        {
            "shopguard": {
                "command": sys.executable,
                "args": [str(MCP_SERVER_PATH)],
                "transport": "stdio",
            }
        }
    )
    tools = await client.get_tools()
    return {t.name: t for t in tools}


async def _invoke_guarded_mcp_tool(
    agent_name: str,
    tool_name: str,
    arguments: dict[str, Any],
    mcp_tools: dict[str, Any],
    tool_guard: ToolGuardrail,
    collector: LocalTraceCollector,
    usage: TokenUsage,
) -> str:
    """Викликає MCP-інструмент після перевірки ToolGuardrail (allowlist + Pydantic)."""
    with collector.span(
        name=f"mcp_tool:{tool_name}",
        run_type="tool",
        inputs={"agent": agent_name, "arguments": arguments},
        metadata={"transport": "stdio", "server": "ShopGuardOrderMCP"},
    ) as span:
        check = tool_guard.validate(agent_name, tool_name, arguments)
        if not check.allowed:
            span.status = "blocked"
            span.outputs = {"blocked": True, "reason": check.reason}
            return json.dumps({"blocked_by_guardrail": True, "reason": check.reason}, ensure_ascii=False)

        tool_obj = mcp_tools.get(tool_name)
        if tool_obj is None:
            span.status = "error"
            return json.dumps({"error": f"MCP tool '{tool_name}' недоступний."}, ensure_ascii=False)

        raw = await tool_obj.ainvoke(check.validated_args)
        usage.tool_calls += 1
        text_out = _normalize_mcp_output(raw)
        span.outputs = {"result_preview": text_out[:300]}
        return text_out


async def _run_react_specialist(
    agent_name: str,
    system_prompt: str,
    task_prompt: str,
    allowed_tool_names: list[str],
    llm: ChatGoogleGenerativeAI,
    mcp_tools: dict[str, Any],
    tool_guard: ToolGuardrail,
    collector: LocalTraceCollector,
    usage: TokenUsage,
    callbacks: list[Any],
    max_tool_rounds: int = 3,
) -> str:
    """Виконує ReAct-цикл спеціалізованого агента з прив'язкою лише дозволених MCP tools."""
    bound_tools = [mcp_tools[name] for name in allowed_tool_names if name in mcp_tools]
    llm_with_tools = llm.bind_tools(bound_tools)

    messages: list[Any] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=task_prompt),
    ]

    for _ in range(max_tool_rounds):
        ai_msg = await llm_with_tools.ainvoke(
            messages,
            config={"callbacks": callbacks, "metadata": {"langgraph_node": agent_name}},
        )
        messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            return extract_text(ai_msg.content)

        for tc in ai_msg.tool_calls:
            tool_res = await _invoke_guarded_mcp_tool(
                agent_name=agent_name,
                tool_name=tc["name"],
                arguments=tc.get("args", {}),
                mcp_tools=mcp_tools,
                tool_guard=tool_guard,
                collector=collector,
                usage=usage,
            )
            messages.append(ToolMessage(content=tool_res, tool_call_id=tc["id"]))

    # Фінальний синтез, якщо ліміт tool-раундів вичерпано
    final_msg = await llm.ainvoke(
        messages + [HumanMessage(content="Підсумуй отримані результати українською мовою.")],
        config={"callbacks": callbacks, "metadata": {"langgraph_node": agent_name}},
    )
    return extract_text(final_msg.content)


def build_langgraph_mas(
    config: AppConfig,
    mcp_tools: dict[str, Any],
    collector: LocalTraceCollector,
    usage: TokenUsage,
    callbacks: list[Any],
    checkpointer: MemorySaver | None = None,
):
    """Збирає та компілює LangGraph StateGraph із Supervisor, 3 агентами, Guardrails і HITL."""
    llm = _build_llm(config)
    input_guard = InputGuardrail()
    tool_guard = ToolGuardrail()
    output_guard = OutputGuardrail()

    # --- Вузол 0: Input Guardrail ---
    def input_guard_node(state: MASState) -> MASState:
        with collector.span(
            name="guardrail:input_injection_check",
            run_type="guardrail",
            inputs={"query_preview": state["user_query"][:180]},
        ) as span:
            res = input_guard.check(state["user_query"])
            span.outputs = {
                "allowed": res.allowed,
                "risk_level": res.risk_level,
                "matched_rules": res.matched_rules,
            }
            if not res.allowed:
                span.status = "blocked"
                return {
                    "blocked": True,
                    "block_reason": res.reason,
                    "final_response": f"[ЗАБЛОКОВАНО INPUT GUARDRAIL] {res.reason}",
                    "completed_agents": [],
                    "step_count": 0,
                    "handoff_log": [],
                }
            return {
                "blocked": False,
                "completed_agents": [],
                "step_count": 0,
                "handoff_log": [],
            }

    def route_after_input_guard(state: MASState) -> str:
        return END if state.get("blocked") else "supervisor"

    # --- Вузол 1: Supervisor / Coordinator ---
    async def supervisor_node(state: MASState) -> MASState:
        completed = list(state.get("completed_agents", []))
        step_count = int(state.get("step_count", 0)) + 1
        handoff_log = list(state.get("handoff_log", []))

        with collector.span(
            name=f"agent:supervisor(step_{step_count})",
            run_type="chain",
            inputs={"completed_agents": completed, "step": step_count},
        ) as span:
            # Якщо всі 3 спеціалісти вже відпрацювали або досягнуто ліміт кроків — формуємо відповідь
            if len(completed) >= 3 or step_count > 5:
                next_agent = "FINISH"
                instruction = "Усі перевірки завершено, формую фінальний звіт."
            else:
                supervisor_prompt = (
                    "Ти — Supervisor мультиагентної системи підтримки e-commerce ShopGuard AI.\n"
                    "Твої підлеглі агенти та правила handoff:\n"
                    "1. order_agent — перевіряє замовлення та складські залишки (викликається першим).\n"
                    "2. policy_agent — перевіряє політику повернення та fraud risk (після order_agent).\n"
                    "3. billing_agent — ініціює повернення коштів через HITL (після policy_agent, якщо запит стосується повернення).\n"
                    "4. FINISH — коли всі потрібні агенти вже відпрацювали.\n\n"
                    f"Запит користувача: {state['user_query']}\n"
                    f"Вже відпрацювали: {completed}\n"
                    f"Звіт order_agent: {state.get('order_report', 'ще немає')}\n"
                    f"Звіт policy_agent: {state.get('policy_report', 'ще немає')}\n"
                    f"Звіт billing_agent: {state.get('billing_report', 'ще немає')}\n\n"
                    "Обери ОДНОГО наступного агента, якого ще немає у списку 'Вже відпрацювали', "
                    "або FINISH."
                )
                structured_llm = llm.with_structured_output(SupervisorDecision)
                decision = await structured_llm.ainvoke(
                    [HumanMessage(content=supervisor_prompt)],
                    config={"callbacks": callbacks, "metadata": {"langgraph_node": "supervisor"}},
                )
                next_agent = decision.next_agent
                instruction = decision.handoff_instruction

                # Захист від повторного виклику вже виконаного агента
                if next_agent in completed:
                    for candidate in ("order_agent", "policy_agent", "billing_agent"):
                        if candidate not in completed:
                            next_agent = candidate
                            break
                    else:
                        next_agent = "FINISH"

            handoff_log.append({"from": "supervisor", "to": next_agent, "instruction": instruction})
            span.outputs = {"next_agent": next_agent, "instruction": instruction}

            updates: MASState = {
                "next_agent": next_agent,
                "handoff_instruction": instruction,
                "step_count": step_count,
                "handoff_log": handoff_log,
            }

            # Якщо FINISH — Supervisor синтезує фінальну відповідь клієнту
            if next_agent == "FINISH":
                synth_prompt = (
                    "Ти — Supervisor ShopGuard AI. Сформуй чітку, структуровану фінальну відповідь "
                    "українською мовою на основі звітів спеціалістів.\n"
                    "Включи деталі замовлення, статус наявності заміни, висновок щодо політики повернення "
                    "та статус транзакції повернення коштів (включно з результатом HITL-підтвердження).\n\n"
                    f"Запит: {state['user_query']}\n"
                    f"[Order Agent]: {state.get('order_report', '—')}\n"
                    f"[Policy Agent]: {state.get('policy_report', '—')}\n"
                    f"[Billing Agent]: {state.get('billing_report', '—')}\n"
                )
                final_msg = await llm.ainvoke(
                    [HumanMessage(content=synth_prompt)],
                    config={"callbacks": callbacks, "metadata": {"langgraph_node": "supervisor_synthesis"}},
                )
                updates["raw_final_response"] = extract_text(final_msg.content)

            return updates

    def route_from_supervisor(state: MASState) -> str:
        nxt = state.get("next_agent", "FINISH")
        return "output_guard" if nxt == "FINISH" else nxt

    # --- Вузол 2: Order & Inventory Agent ---
    async def order_agent_node(state: MASState) -> MASState:
        with collector.span(
            name="agent:order_agent",
            run_type="chain",
            inputs={"instruction": state.get("handoff_instruction", "")},
        ) as span:
            report = await _run_react_specialist(
                agent_name="order_agent",
                system_prompt=(
                    "Ти — Order & Inventory Specialist. Використовуй MCP-інструменти "
                    "`get_order_details` та `check_inventory`, щоб отримати деталі замовлення "
                    "та перевірити наявність товару для заміни. Відповідай стисло українською."
                ),
                task_prompt=(
                    f"Запит користувача: {state['user_query']}\n"
                    f"Вказівка Supervisor: {state.get('handoff_instruction', '')}"
                ),
                allowed_tool_names=["get_order_details", "check_inventory"],
                llm=llm,
                mcp_tools=mcp_tools,
                tool_guard=tool_guard,
                collector=collector,
                usage=usage,
                callbacks=callbacks,
            )
            span.outputs = {"report_preview": report[:260]}
            return {
                "order_report": report,
                "completed_agents": list(state.get("completed_agents", [])) + ["order_agent"],
            }

    # --- Вузол 3: Policy & Fraud Analyst Agent ---
    async def policy_agent_node(state: MASState) -> MASState:
        with collector.span(
            name="agent:policy_agent",
            run_type="chain",
            inputs={"instruction": state.get("handoff_instruction", "")},
        ) as span:
            report = await _run_react_specialist(
                agent_name="policy_agent",
                system_prompt=(
                    "Ти — Policy & Fraud Analyst. Виклич MCP-інструмент `verify_return_policy` "
                    "(і за потреби `get_order_details`), щоб перевірити право на повернення, "
                    "строк доставки та fraud_risk_score. Відповідай стисло українською."
                ),
                task_prompt=(
                    f"Запит користувача: {state['user_query']}\n"
                    f"Дані від order_agent: {state.get('order_report', '')}\n"
                    f"Вказівка Supervisor: {state.get('handoff_instruction', '')}"
                ),
                allowed_tool_names=["get_order_details", "verify_return_policy"],
                llm=llm,
                mcp_tools=mcp_tools,
                tool_guard=tool_guard,
                collector=collector,
                usage=usage,
                callbacks=callbacks,
            )
            span.outputs = {"report_preview": report[:260]}
            return {
                "policy_report": report,
                "completed_agents": list(state.get("completed_agents", [])) + ["policy_agent"],
            }

    # --- Вузол 4a: Billing & Refund Executor (підготовка заявки повернення) ---
    async def billing_agent_node(state: MASState) -> MASState:
        with collector.span(
            name="agent:billing_agent",
            run_type="chain",
            inputs={"instruction": state.get("handoff_instruction", "")},
        ) as span:
            proposal_prompt = (
                "Ти — Billing & Refund Executor. На основі звітів order_agent та policy_agent "
                "визнач параметри для ризикового інструмента `issue_refund`.\n"
                f"Запит: {state['user_query']}\n"
                f"Звіт order_agent: {state.get('order_report', '')}\n"
                f"Звіт policy_agent: {state.get('policy_report', '')}\n"
                "Якщо замовлення підпадає під повернення, встанови should_refund=true та точні "
                "order_id, amount_usd і reason."
            )
            structured_billing = llm.with_structured_output(RefundProposal)
            proposal: RefundProposal = await structured_billing.ainvoke(
                [HumanMessage(content=proposal_prompt)],
                config={"callbacks": callbacks, "metadata": {"langgraph_node": "billing_agent"}},
            )
            proposal_dict = proposal.model_dump()
            span.outputs = proposal_dict

            if not proposal.should_refund:
                return {
                    "refund_proposal": proposal_dict,
                    "billing_report": f"Повернення коштів не ініційовано. {proposal.summary}",
                    "completed_agents": list(state.get("completed_agents", [])) + ["billing_agent"],
                }

            return {"refund_proposal": proposal_dict}

    def route_after_billing(state: MASState) -> str:
        proposal = state.get("refund_proposal", {})
        return "hitl_approval" if proposal.get("should_refund") else "supervisor"

    # --- Вузол 4b: Human-in-the-Loop (interrupt + виконання ризикового MCP issue_refund) ---
    async def hitl_approval_node(state: MASState) -> MASState:
        proposal = state.get("refund_proposal", {})
        hitl_payload = {
            "action": "issue_refund",
            "order_id": proposal.get("order_id", ""),
            "amount_usd": float(proposal.get("amount_usd", 0.0)),
            "reason": proposal.get("reason", ""),
            "warning": "РИЗИКОВА ФІНАНСОВА ОПЕРАЦІЯ: потрібне підтвердження людини-оператора.",
        }
        # Зупиняємо граф і чекаємо Command(resume=...) від людини-оператора
        human_decision: dict[str, Any] = interrupt(hitl_payload)

        with collector.span(
            name="hitl:issue_refund_approval",
            run_type="hitl",
            inputs=hitl_payload,
        ) as hitl_span:
            approved = bool(human_decision.get("approved", False))
            approved_by = str(human_decision.get("approved_by", "")).strip()
            comment = str(human_decision.get("comment", "")).strip()
            final_amount = float(human_decision.get("amount_usd", hitl_payload["amount_usd"]))

            hitl_span.outputs = {
                "approved": approved,
                "approved_by": approved_by,
                "final_amount_usd": final_amount,
                "comment": comment,
            }

            if not approved:
                hitl_span.status = "rejected"
                report = (
                    f"Повернення коштів для {hitl_payload['order_id']} на суму ${final_amount:.2f} "
                    f"ВІДХИЛЕНО оператором ({approved_by or 'operator'}). Коментар: {comment or 'без коментаря'}."
                )
            else:
                refund_json = await _invoke_guarded_mcp_tool(
                    agent_name="billing_agent",
                    tool_name="issue_refund",
                    arguments={
                        "order_id": hitl_payload["order_id"],
                        "amount": final_amount,
                        "reason": hitl_payload["reason"],
                        "approved_by": approved_by,
                    },
                    mcp_tools=mcp_tools,
                    tool_guard=tool_guard,
                    collector=collector,
                    usage=usage,
                )
                report = (
                    f"Оператор {approved_by} ПІДТВЕРДИВ повернення коштів (HITL). "
                    f"Результат MCP issue_refund: {refund_json}"
                )

        return {
            "hitl_decision": human_decision,
            "billing_report": report,
            "completed_agents": list(state.get("completed_agents", [])) + ["billing_agent"],
        }

    # --- Вузол 5: Output Guardrail (PII Redaction) ---
    def output_guard_node(state: MASState) -> MASState:
        raw_text = state.get("raw_final_response", "")
        with collector.span(
            name="guardrail:output_pii_redaction",
            run_type="guardrail",
            inputs={"raw_length": len(raw_text)},
        ) as span:
            redacted = output_guard.redact(raw_text)
            span.outputs = {
                "had_pii": redacted.had_pii,
                "redacted_categories": redacted.redacted_categories,
            }
            return {
                "final_response": redacted.sanitized_text,
                "redacted_pii": redacted.redacted_categories,
            }

    # --- Збірка графа ---
    builder = StateGraph(MASState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("order_agent", order_agent_node)
    builder.add_node("policy_agent", policy_agent_node)
    builder.add_node("billing_agent", billing_agent_node)
    builder.add_node("hitl_approval", hitl_approval_node)
    builder.add_node("output_guard", output_guard_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        route_after_input_guard,
        {"supervisor": "supervisor", END: END},
    )
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "order_agent": "order_agent",
            "policy_agent": "policy_agent",
            "billing_agent": "billing_agent",
            "output_guard": "output_guard",
        },
    )
    # Після кожного спеціаліста керування повертається до Supervisor (hub-and-spoke handoff)
    builder.add_edge("order_agent", "supervisor")
    builder.add_edge("policy_agent", "supervisor")
    builder.add_conditional_edges(
        "billing_agent",
        route_after_billing,
        {"hitl_approval": "hitl_approval", "supervisor": "supervisor"},
    )
    builder.add_edge("hitl_approval", "supervisor")
    builder.add_edge("output_guard", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


async def run_langgraph_mas(
    user_query: str,
    hitl_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    save_trace: bool = True,
    trace_filename: str = "langgraph_trace.json",
) -> dict[str, Any]:
    """
    Повний запуск LangGraph MAS із підключенням до MCP-сервера, HITL та збереженням JSON-трейсу.

    Args:
        user_query: Запит клієнта/оператора.
        hitl_handler: Функція, яка приймає payload з `interrupt()` і повертає рішення людини
                      (`{"approved": True, "approved_by": "operator_anna", "comment": "..."}`).
        save_trace: Чи зберігати JSON-трейс у папку `traces/`.
        trace_filename: Ім'я файлу трейсу.
    """
    config = load_config()
    usage = TokenUsage(model=config.gemini_model)
    collector = LocalTraceCollector(
        framework="LangGraph",
        project_name=config.langsmith_project,
        model=config.gemini_model,
        langsmith_cloud_enabled=config.langsmith_tracing,
    )
    cb = LangChainTraceCallback(collector=collector, usage=usage)

    t0 = time.perf_counter()
    mcp_tools = await _load_mcp_tools_map()
    graph = build_langgraph_mas(
        config=config,
        mcp_tools=mcp_tools,
        collector=collector,
        usage=usage,
        callbacks=[cb],
    )

    thread_id = f"shopguard-{uuid.uuid4().hex[:8]}"
    run_cfg = {"configurable": {"thread_id": thread_id}, "callbacks": [cb]}

    hitl_payload: dict[str, Any] | None = None
    with collector.span(
        name="workflow:langgraph_shopguard_mas",
        run_type="chain",
        inputs={"user_query": user_query, "thread_id": thread_id},
    ) as root_span:
        state = await graph.ainvoke({"user_query": user_query}, config=run_cfg)

        # Обробляємо HITL interrupt, якщо граф зупинився перед ризиковим issue_refund
        if "__interrupt__" in state and state["__interrupt__"]:
            intr = state["__interrupt__"][0]
            hitl_payload = intr.value if hasattr(intr, "value") else intr
            if hitl_handler is not None:
                human_decision = hitl_handler(hitl_payload)
            else:
                human_decision = {
                    "approved": True,
                    "approved_by": "operator_anna",
                    "comment": "Автоматичне демо-підтвердження оператора для тестування HITL.",
                }
            state = await graph.ainvoke(Command(resume=human_decision), config=run_cfg)

        root_span.outputs = {
            "blocked": bool(state.get("blocked", False)),
            "handoffs": len(state.get("handoff_log", [])),
            "hitl_triggered": hitl_payload is not None,
        }

    usage.duration_sec = time.perf_counter() - t0

    trace_path = None
    if save_trace:
        trace_path = str(collector.save_json(TRACES_DIR / trace_filename, usage=usage))

    return {
        "framework": "LangGraph",
        "thread_id": thread_id,
        "blocked": bool(state.get("blocked", False)),
        "hitl_triggered": hitl_payload is not None,
        "hitl_payload": hitl_payload,
        "hitl_decision": state.get("hitl_decision"),
        "handoff_log": state.get("handoff_log", []),
        "redacted_pii": state.get("redacted_pii", {}),
        "final_response": state.get("final_response", ""),
        "usage": usage.to_dict(),
        "trace_path": trace_path,
    }
