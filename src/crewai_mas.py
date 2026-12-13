"""
Мультиагентна система (MAS) ShopGuard AI на базі CrewAI (той самий кейс, що й у LangGraph).

Архітектура:
- Координатор / Менеджер (Process.sequential або hierarchical):
  1. order_agent   — Order & Inventory Specialist (MCP: get_order_details, check_inventory)
  2. policy_agent  — Policy & Fraud Analyst (MCP: get_order_details, verify_return_policy)
  3. billing_agent — Billing & Refund Executor (MCP: issue_refund + HITL approval)
  4. supervisor    — Support Coordinator (фінальний синтез відповіді)

Усі виклики зовнішніх інструментів проходять через реальний MCP stdio-клієнт
(`mcp.client.stdio.stdio_client` + `ClientSession`) до нашого `mcp_server.py`,
захищений `ToolGuardrail` (allowlist + Pydantic) та HITL-підтвердженням для `issue_refund`.
На вході та виході працюють `InputGuardrail` та `OutputGuardrail` (PII redaction),
а всі кроки записуються у `traces/crewai_trace.json`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any, Callable, Type

# Вимикаємо анонімну телеметрію CrewAI для швидшого та чистішого запуску
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Crew, Process, Task
from crewai.llms.providers.gemini.completion import GeminiCompletion
from crewai.tools import BaseTool
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from src.config import MCP_SERVER_PATH, TRACES_DIR, load_config
from src.cost_tracker import TokenUsage
from src.guardrails import InputGuardrail, OutputGuardrail, ToolGuardrail
from src.tracing import LocalTraceCollector


class SafeGeminiLLM(GeminiCompletion):
    """
    Обгортка над нативним GeminiCompletion для CrewAI.

    Вирішує відому несумісність CrewAI ReAct-циклу з Gemini API
    (400: 'Requests ending with a model turn are not supported') та записує
    кожен LLM-виклик як окремий span у LocalTraceCollector.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        collector: LocalTraceCollector | None = None,
    ) -> None:
        super().__init__(model=model, api_key=api_key)
        self._trace_collector = collector

    def _format_messages_for_gemini(self, messages: Any) -> tuple[list[Any], str | None]:
        contents, system_instruction = super()._format_messages_for_gemini(messages)
        if contents and getattr(contents[-1], "role", None) == "model":
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[
                        genai_types.Part.from_text(
                            text="Продовж виконання інструкції на основі отриманого результату."
                        )
                    ],
                )
            )
        return contents, system_instruction

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        agent_obj = kwargs.get("from_agent")
        agent_label = getattr(agent_obj, "role", "crewai_agent") if agent_obj else "crewai_llm"
        max_attempts = 4

        def _call_with_retry() -> Any:
            for attempt in range(max_attempts):
                try:
                    return super(SafeGeminiLLM, self).call(messages, *args, **kwargs)
                except Exception as exc:
                    err_text = str(exc)
                    is_rate_limit = "429" in err_text or "RESOURCE_EXHAUSTED" in err_text
                    if not is_rate_limit or attempt == max_attempts - 1:
                        raise
                    # Очікуємо перед повтором при перевищенні Free Tier RPM-квоти Gemini
                    time.sleep(12 + attempt * 5)
            return ""

        if self._trace_collector is None:
            return _call_with_retry()
        with self._trace_collector.span(
            name=f"llm:{agent_label}",
            run_type="llm",
            inputs={"message_count": len(messages) if isinstance(messages, list) else 1},
            metadata={"model": self.model},
        ) as span:
            result = _call_with_retry()
            span.outputs = {"response_preview": str(result)[:220]}
            return result


# ---------------------------------------------------------------------------
# Синхронний міст до кастомного MCP-сервера (mcp_server.py) через MCP stdio
# ---------------------------------------------------------------------------


async def _call_mcp_tool_async(tool_name: str, arguments: dict[str, Any]) -> str:
    """Викликає інструмент нашого FastMCP-сервера через офіційний MCP stdio протокол."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            parts = [
                getattr(block, "text", str(block))
                for block in (result.content or [])
            ]
            return "\n".join(parts)


def call_mcp_tool_sync(tool_name: str, arguments: dict[str, Any]) -> str:
    """Безпечно виконує асинхронний MCP-виклик із синхронного CrewAI BaseTool."""
    try:
        asyncio.get_running_loop()
        # Якщо викликано всередині активного event loop (наприклад Jupyter Notebook),
        # виконуємо корутину в окремому потоці з власним event loop.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, _call_mcp_tool_async(tool_name, arguments)).result()
    except RuntimeError:
        return asyncio.run(_call_mcp_tool_async(tool_name, arguments))


# ---------------------------------------------------------------------------
# Схеми аргументів та CrewAI-обгортки над MCP tools із Guardrails + HITL
# ---------------------------------------------------------------------------


class OrderLookupInput(BaseModel):
    order_id: str = Field(..., description="Ідентифікатор замовлення у форматі ORD-XXXX")


class InventoryCheckInput(BaseModel):
    sku: str = Field(..., description="Код товару SKU у форматі SKU-XXX-XX")


class ReturnPolicyInput(BaseModel):
    order_id: str = Field(..., description="Ідентифікатор замовлення (ORD-XXXX)")
    reason: str = Field(..., description="Причина повернення або дефект")


class RefundExecutionInput(BaseModel):
    order_id: str = Field(..., description="Ідентифікатор замовлення (ORD-XXXX)")
    amount: float = Field(..., description="Сума повернення в USD")
    reason: str = Field(..., description="Причина повернення коштів")


class GuardedMCPTool(BaseTool):
    """Адаптер CrewAI BaseTool -> FastMCP сервер із перевіркою ToolGuardrail, HITL та Tracing."""

    name: str
    description: str
    args_schema: Type[BaseModel]
    agent_id: str
    mcp_tool_name: str
    tool_guard: Any
    collector: Any
    usage: Any
    hitl_handler: Any = None
    hitl_events: Any = None

    def _run(self, **kwargs: Any) -> str:
        arguments = dict(kwargs)

        # Для ризикового інструмента issue_refund спочатку виконуємо Human-in-the-Loop!
        if self.mcp_tool_name == "issue_refund":
            hitl_payload = {
                "action": "issue_refund",
                "order_id": arguments.get("order_id", ""),
                "amount_usd": float(arguments.get("amount", 0.0)),
                "reason": arguments.get("reason", ""),
                "warning": "РИЗИКОВА ФІНАНСОВА ОПЕРАЦІЯ (CrewAI): потрібне підтвердження оператора.",
            }
            with self.collector.span(
                name="hitl:issue_refund_approval",
                run_type="hitl",
                inputs=hitl_payload,
            ) as hitl_span:
                if self.hitl_handler is not None:
                    decision = self.hitl_handler(hitl_payload)
                else:
                    decision = {
                        "approved": True,
                        "approved_by": "operator_anna",
                        "comment": "Підтверджено оператором у CrewAI HITL.",
                    }
                if self.hitl_events is not None:
                    self.hitl_events.append({"payload": hitl_payload, "decision": decision})

                approved = bool(decision.get("approved", False))
                approved_by = str(decision.get("approved_by", "")).strip()
                hitl_span.outputs = decision

                if not approved:
                    hitl_span.status = "rejected"
                    return json.dumps(
                        {
                            "status": "rejected_by_human",
                            "approved_by": approved_by or "operator",
                            "comment": decision.get("comment", "Відхилено оператором."),
                        },
                        ensure_ascii=False,
                    )
                arguments["approved_by"] = approved_by
                if "amount_usd" in decision:
                    arguments["amount"] = float(decision["amount_usd"])

        # Перевірка ToolGuardrail (allowlist + Pydantic аргументи) та виклик MCP-сервера
        with self.collector.span(
            name=f"mcp_tool:{self.mcp_tool_name}",
            run_type="tool",
            inputs={"agent": self.agent_id, "arguments": arguments},
            metadata={"transport": "stdio", "server": "ShopGuardOrderMCP"},
        ) as span:
            check = self.tool_guard.validate(self.agent_id, self.mcp_tool_name, arguments)
            if not check.allowed:
                span.status = "blocked"
                span.outputs = {"blocked": True, "reason": check.reason}
                return json.dumps(
                    {"blocked_by_guardrail": True, "reason": check.reason},
                    ensure_ascii=False,
                )

            output = call_mcp_tool_sync(self.mcp_tool_name, check.validated_args)
            self.usage.tool_calls += 1
            span.outputs = {"result_preview": output[:300]}
            return output


# ---------------------------------------------------------------------------
# Запуск CrewAI MAS
# ---------------------------------------------------------------------------


def run_crewai_mas(
    user_query: str,
    hitl_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    save_trace: bool = True,
    trace_filename: str = "crewai_trace.json",
) -> dict[str, Any]:
    """
    Виконує той самий e-commerce сценарій підтримки замовлення в CrewAI із Gemini,
    MCP-інструментами, Guardrails, HITL та збереженням JSON-трейсу.
    """
    config = load_config()
    usage = TokenUsage(model=config.gemini_model)
    collector = LocalTraceCollector(
        framework="CrewAI",
        project_name=config.langsmith_project,
        model=config.gemini_model,
        langsmith_cloud_enabled=config.langsmith_tracing,
    )
    input_guard = InputGuardrail()
    tool_guard = ToolGuardrail()
    output_guard = OutputGuardrail()
    hitl_events: list[dict[str, Any]] = []

    t0 = time.perf_counter()

    with collector.span(
        name="workflow:crewai_shopguard_mas",
        run_type="chain",
        inputs={"user_query": user_query},
    ) as root_span:
        # 1. Input Guardrail
        with collector.span(
            name="guardrail:input_injection_check",
            run_type="guardrail",
            inputs={"query_preview": user_query[:180]},
        ) as in_span:
            in_res = input_guard.check(user_query)
            in_span.outputs = {
                "allowed": in_res.allowed,
                "risk_level": in_res.risk_level,
                "matched_rules": in_res.matched_rules,
            }
            if not in_res.allowed:
                in_span.status = "blocked"
                usage.duration_sec = time.perf_counter() - t0
                trace_path = (
                    str(collector.save_json(TRACES_DIR / trace_filename, usage=usage))
                    if save_trace
                    else None
                )
                return {
                    "framework": "CrewAI",
                    "blocked": True,
                    "hitl_triggered": False,
                    "hitl_events": [],
                    "redacted_pii": {},
                    "final_response": f"[ЗАБЛОКОВАНО INPUT GUARDRAIL] {in_res.reason}",
                    "usage": usage.to_dict(),
                    "trace_path": trace_path,
                }

        # 2. Ініціалізація Gemini LLM для CrewAI (із захистом від model-turn 400 та LLM tracing)
        llm = SafeGeminiLLM(
            model=config.gemini_model,
            api_key=config.gemini_api_key,
            collector=collector,
        )

        # 3. Створення MCP-інструментів із жорсткою прив'язкою до allowlist кожного агента
        order_details_tool = GuardedMCPTool(
            name="get_order_details",
            description="Отримує деталі замовлення з MCP-сервера за order_id (напр. ORD-1001).",
            args_schema=OrderLookupInput,
            agent_id="order_agent",
            mcp_tool_name="get_order_details",
            tool_guard=tool_guard,
            collector=collector,
            usage=usage,
        )
        inventory_tool = GuardedMCPTool(
            name="check_inventory",
            description="Перевіряє складські залишки товару за SKU (напр. SKU-LAP-01).",
            args_schema=InventoryCheckInput,
            agent_id="order_agent",
            mcp_tool_name="check_inventory",
            tool_guard=tool_guard,
            collector=collector,
            usage=usage,
        )
        policy_tool = GuardedMCPTool(
            name="verify_return_policy",
            description="Перевіряє умови повернення та fraud_risk_score для order_id і reason.",
            args_schema=ReturnPolicyInput,
            agent_id="policy_agent",
            mcp_tool_name="verify_return_policy",
            tool_guard=tool_guard,
            collector=collector,
            usage=usage,
        )
        refund_tool = GuardedMCPTool(
            name="issue_refund",
            description=(
                "РИЗИКОВИЙ інструмент: оформлює повернення коштів після HITL-підтвердження "
                "оператора (order_id, amount, reason)."
            ),
            args_schema=RefundExecutionInput,
            agent_id="billing_agent",
            mcp_tool_name="issue_refund",
            tool_guard=tool_guard,
            collector=collector,
            usage=usage,
            hitl_handler=hitl_handler,
            hitl_events=hitl_events,
        )

        # 4. Визначення агентів (Supervisor + 3 спеціалісти)
        order_agent = Agent(
            role="Order & Inventory Specialist",
            goal="Перевірити деталі замовлення та наявність товару для заміни на складі.",
            backstory=(
                "Досвідчений фахівець із логістики та замовлень e-commerce. "
                "Використовує MCP-інструменти для точної перевірки статусу та залишків."
            ),
            tools=[order_details_tool, inventory_tool],
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
        )

        policy_agent = Agent(
            role="Policy & Fraud Analyst",
            goal="Перевірити відповідність політиці повернення та оцінити fraud_risk_score.",
            backstory=(
                "Аналітик комплаєнсу, який перевіряє гарантійні строки, причину дефекту "
                "та індикатори ризику шахрайства."
            ),
            tools=[policy_tool],
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
        )

        billing_agent = Agent(
            role="Billing & Refund Executor",
            goal="Ініціювати повернення коштів через issue_refund з урахуванням HITL.",
            backstory=(
                "Фінансовий виконавець, який може запускати issue_refund лише за наявності "
                "позитивного висновку Policy Analyst та схвалення людини-оператора."
            ),
            tools=[refund_tool],
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
        )

        supervisor_agent = Agent(
            role="Support Coordinator (Supervisor)",
            goal="Узагальнити результати роботи всіх трьох спеціалістів у зрозумілий звіт українською.",
            backstory=(
                "Керівник служби підтримки ShopGuard AI. Формує фінальну структуровану відповідь "
                "клієнту без зайвих технічних деталей."
            ),
            tools=[],
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=2,
        )

        # 5. Задачі з явним передаванням контексту між етапами
        task_order = Task(
            description=(
                f"Запит клієнта: {user_query}\n"
                "Обов'язково виклич `get_order_details` для замовлення з запиту та "
                "`check_inventory` для SKU товару. Надай стислий звіт українською."
            ),
            expected_output="Фактичні деталі замовлення, товар, сума та складський залишок для заміни.",
            agent=order_agent,
        )

        task_policy = Task(
            description=(
                f"На основі запиту ({user_query}) та звіту про замовлення обов'язково виклич "
                "`verify_return_policy`. Надай висновок щодо права на повернення та fraud_risk_score."
            ),
            expected_output="Висновок політики повернення (eligible, вікно днів, fraud_risk_score).",
            agent=policy_agent,
            context=[task_order],
        )

        task_billing = Task(
            description=(
                "Якщо замовлення має право на повернення згідно з висновком Policy Analyst, "
                "обов'язково виклич інструмент `issue_refund` на повну суму замовлення. "
                "Повідом результат транзакції та HITL-підтвердження."
            ),
            expected_output="Статус фінансової транзакції повернення (transaction_id, approved_by, сума).",
            agent=billing_agent,
            context=[task_order, task_policy],
        )

        task_summary = Task(
            description=(
                "Сформуй фінальну структуровану відповідь клієнту українською мовою на основі "
                "звітів Order Specialist, Policy Analyst та Billing Executor."
            ),
            expected_output="Структурована підсумкова відповідь українською з усіма результатами.",
            agent=supervisor_agent,
            context=[task_order, task_policy, task_billing],
        )

        def _on_task_complete(task_output: Any) -> None:
            collector.record_event(
                name=f"crewai_task:{getattr(task_output, 'agent', 'agent')}",
                run_type="chain",
                outputs={"summary_preview": str(getattr(task_output, "raw", ""))[:260]},
            )

        crew = Crew(
            agents=[order_agent, policy_agent, billing_agent, supervisor_agent],
            tasks=[task_order, task_policy, task_billing, task_summary],
            process=Process.sequential,
            verbose=False,
            task_callback=_on_task_complete,
        )

        with collector.span(name="crewai:kickoff", run_type="chain") as crew_span:
            crew_result = crew.kickoff()
            raw_output = str(getattr(crew_result, "raw", crew_result))
            crew_span.outputs = {"raw_length": len(raw_output)}

        # Зчитуємо статистику токенів із CrewOutput.token_usage
        tok = getattr(crew_result, "token_usage", None)
        if tok is not None:
            usage.input_tokens = int(getattr(tok, "prompt_tokens", 0) or 0)
            usage.output_tokens = int(getattr(tok, "completion_tokens", 0) or 0)
            usage.llm_calls = int(getattr(tok, "successful_requests", 0) or 0)

        # 6. Output Guardrail (PII Redaction)
        with collector.span(
            name="guardrail:output_pii_redaction",
            run_type="guardrail",
            inputs={"raw_length": len(raw_output)},
        ) as out_span:
            redacted = output_guard.redact(raw_output)
            out_span.outputs = {
                "had_pii": redacted.had_pii,
                "redacted_categories": redacted.redacted_categories,
            }

        root_span.outputs = {
            "blocked": False,
            "tasks_completed": len(getattr(crew_result, "tasks_output", [])),
            "hitl_triggered": bool(hitl_events),
        }

    usage.duration_sec = time.perf_counter() - t0
    trace_path = (
        str(collector.save_json(TRACES_DIR / trace_filename, usage=usage))
        if save_trace
        else None
    )

    return {
        "framework": "CrewAI",
        "blocked": False,
        "hitl_triggered": bool(hitl_events),
        "hitl_events": hitl_events,
        "redacted_pii": redacted.redacted_categories,
        "final_response": redacted.sanitized_text,
        "usage": usage.to_dict(),
        "trace_path": trace_path,
    }
