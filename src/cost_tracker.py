"""
Модуль обліку токенів, часу виконання та орієнтовної вартості запитів Gemini API.

Забезпечує прозоре порівняння споживання ресурсів між LangGraph та CrewAI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Тарифи Gemini Flash-сімейства (USD за 1 млн токенів, орієнтовні публічні ціни)
GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}
DEFAULT_PRICING = (0.15, 0.60)


@dataclass
class TokenUsage:
    """Агрегована статистика використання токенів та вартості."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    duration_sec: float = 0.0
    per_agent_calls: dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        """Обчислює орієнтовну вартість викликів у USD."""
        clean_model = self.model.replace("gemini/", "").replace("models/", "")
        in_price, out_price = GEMINI_PRICING_PER_1M.get(clean_model, DEFAULT_PRICING)
        return round(
            (self.input_tokens / 1_000_000) * in_price
            + (self.output_tokens / 1_000_000) * out_price,
            6,
        )

    def add_call(
        self,
        input_tokens: int,
        output_tokens: int,
        agent_name: str | None = None,
    ) -> None:
        """Реєструє один LLM-виклик."""
        self.input_tokens += max(0, int(input_tokens or 0))
        self.output_tokens += max(0, int(output_tokens or 0))
        self.llm_calls += 1
        if agent_name:
            self.per_agent_calls[agent_name] = self.per_agent_calls.get(agent_name, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        """Серіалізація метрик у словник для JSON-звіту."""
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "duration_sec": round(self.duration_sec, 3),
            "estimated_cost_usd": self.estimated_cost_usd,
            "per_agent_calls": dict(self.per_agent_calls),
        }
