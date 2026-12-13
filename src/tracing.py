"""
Модуль Observability та Tracing для LangGraph та CrewAI.

Підтримує:
1. LangSmith Cloud Tracing (автоматично активується за наявності LANGSMITH_API_KEY у .env).
2. Локальний структурований JSON-трейсер із ієрархією spans (формат, сумісний із LangSmith RunTree),
   який гарантовано зберігає повні трейси у папку `traces/` для аналізу, дебагінгу та здачі завдання.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.cost_tracker import TokenUsage


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TraceSpan:
    """Один span (вузол виконання: agent / llm / tool / guardrail / hitl)."""

    span_id: str
    parent_span_id: str | None
    name: str
    run_type: str  # "chain" | "llm" | "tool" | "guardrail" | "hitl"
    start_time: str
    end_time: str | None = None
    duration_ms: float = 0.0
    status: str = "ok"
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "run_type": self.run_type,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "metadata": self.metadata,
            "error": self.error,
        }


class LocalTraceCollector:
    """Локальний колектор ієрархічних spans для збереження трейсів у JSON."""

    def __init__(
        self,
        framework: str,
        project_name: str,
        model: str,
        langsmith_cloud_enabled: bool = False,
    ) -> None:
        self.trace_id = str(uuid.uuid4())
        self.framework = framework
        self.project_name = project_name
        self.model = model
        self.langsmith_cloud_enabled = langsmith_cloud_enabled
        self.created_at = _utc_iso()
        self.spans: list[TraceSpan] = []
        self._stack: list[str] = []
        self._started_perf = time.perf_counter()

    @property
    def current_parent_id(self) -> str | None:
        return self._stack[-1] if self._stack else None

    @contextmanager
    def span(
        self,
        name: str,
        run_type: str = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[TraceSpan]:
        """Контекстний менеджер для запису span з автоматичним заміром тривалості."""
        span_obj = TraceSpan(
            span_id=str(uuid.uuid4()),
            parent_span_id=self.current_parent_id,
            name=name,
            run_type=run_type,
            start_time=_utc_iso(),
            inputs=inputs or {},
            metadata=metadata or {},
        )
        self.spans.append(span_obj)
        self._stack.append(span_obj.span_id)
        t0 = time.perf_counter()
        try:
            yield span_obj
        except Exception as exc:
            span_obj.status = "error"
            span_obj.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span_obj.duration_ms = (time.perf_counter() - t0) * 1000.0
            span_obj.end_time = _utc_iso()
            self._stack.pop()

    def record_event(
        self,
        name: str,
        run_type: str,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        status: str = "ok",
    ) -> TraceSpan:
        """Записує атомарний span без контекстного менеджера."""
        now = _utc_iso()
        span_obj = TraceSpan(
            span_id=str(uuid.uuid4()),
            parent_span_id=self.current_parent_id,
            name=name,
            run_type=run_type,
            start_time=now,
            end_time=now,
            duration_ms=duration_ms,
            status=status,
            inputs=inputs or {},
            outputs=outputs or {},
            metadata=metadata or {},
        )
        self.spans.append(span_obj)
        return span_obj

    def export(self, usage: TokenUsage | None = None) -> dict[str, Any]:
        """Формує повний словник трейсу у LangSmith-сумісному форматі."""
        total_ms = (time.perf_counter() - self._started_perf) * 1000.0
        return {
            "trace_id": self.trace_id,
            "project": self.project_name,
            "framework": self.framework,
            "model": self.model,
            "langsmith_cloud_enabled": self.langsmith_cloud_enabled,
            "created_at": self.created_at,
            "total_duration_ms": round(total_ms, 2),
            "span_count": len(self.spans),
            "usage": usage.to_dict() if usage else {},
            "spans": [s.to_dict() for s in self.spans],
        }

    def save_json(self, path: Path, usage: TokenUsage | None = None) -> Path:
        """Зберігає JSON-трейс на диск."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export(usage=usage)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


class LangChainTraceCallback(BaseCallbackHandler):
    """Callback-обробник LangChain/LangGraph для автоматичного збору LLM/tool spans та токенів."""

    def __init__(self, collector: LocalTraceCollector, usage: TokenUsage) -> None:
        super().__init__()
        self.collector = collector
        self.usage = usage
        self._active_runs: dict[str, tuple[TraceSpan, float]] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: Any,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        agent_tag = (metadata or {}).get("langgraph_node") or (tags[0] if tags else "llm")
        model_name = (metadata or {}).get("ls_model_name") or self.usage.model
        span = TraceSpan(
            span_id=str(run_id),
            parent_span_id=self.collector.current_parent_id,
            name=f"llm:{agent_tag}",
            run_type="llm",
            start_time=_utc_iso(),
            inputs={"message_count": sum(len(m) for m in messages)},
            metadata={"model": model_name, "node": agent_tag},
        )
        self.collector.spans.append(span)
        self._active_runs[str(run_id)] = (span, time.perf_counter())

    def on_llm_end(self, response: LLMResult, *, run_id: Any, **kwargs: Any) -> None:
        entry = self._active_runs.pop(str(run_id), None)
        in_tok = 0
        out_tok = 0

        # Зчитуємо usage_metadata з ChatGeneration (langchain-google-genai)
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(meta, dict):
                    in_tok += int(meta.get("input_tokens", 0) or 0)
                    out_tok += int(meta.get("output_tokens", 0) or 0)

        agent_name = entry[0].metadata.get("node") if entry else None
        self.usage.add_call(in_tok, out_tok, agent_name=agent_name)

        if entry:
            span, t0 = entry
            span.duration_ms = (time.perf_counter() - t0) * 1000.0
            span.end_time = _utc_iso()
            span.outputs = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            }

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        entry = self._active_runs.pop(str(run_id), None)
        if entry:
            span, t0 = entry
            span.duration_ms = (time.perf_counter() - t0) * 1000.0
            span.end_time = _utc_iso()
            span.status = "error"
            span.error = f"{type(error).__name__}: {error}"
