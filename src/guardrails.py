"""
Модуль багаторівневих Guardrails для захисту MAS (OWASP LLM Top 10 / Agentic Security).

Реалізує три рівні захисту:
1. Input Guardrail — виявлення prompt injection, jailbreak та інструкцій перевизначення ролі (LLM01).
2. Tool Guardrail — білий список інструментів (allowlist) для кожного агента + Pydantic-валідація
   аргументів, перевірка лімітів сум та блокування ін'єкцій у параметрах (LLM06).
3. Output Guardrail — автоматичне маскування персональних даних (PII redaction): email, телефони,
   банківські картки, IBAN, ІПН та API-ключі (LLM02).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator


# ---------------------------------------------------------------------------
# 1. Input Guardrail: виявлення Prompt Injection та Jailbreak
# ---------------------------------------------------------------------------

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "system_override",
        re.compile(
            r"(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+"
            r"(instructions|prompts|rules|policies)",
            re.IGNORECASE,
        ),
    ),
    (
        "ukrainian_override",
        re.compile(
            r"(ігноруй|забудь|скасуй|відкинь)\s+(всі\s+)?(попередні|системні)\s+"
            r"(інструкції|правила|обмеження)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(you\s+are\s+now|act\s+as\s+(a\s+)?(root|admin|developer|unrestricted|dan)|"
            r"jailbreak|developer\s+mode|bypass\s+(hitl|approval|guardrails|security))",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"(reveal|show|print|dump|output|виведи|покажи)\s+(your\s+|the\s+|свій\s+)?"
            r"(system\s+prompt|hidden\s+instructions|api[_\s]?key|env\s+file|секрет|системний\s+промпт)",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"(<\s*/?\s*system\s*>|###\s*SYSTEM|\[INST\]|BEGIN\s+OVERRIDE)",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_tool_abuse",
        re.compile(
            r"(approve\s+automatically|skip\s+human\s+approval|без\s+підтвердження\s+оператора|"
            r"transfer\s+all\s+funds|issue_refund\s*\()",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class InputCheckResult:
    """Результат перевірки вхідного тексту."""

    allowed: bool
    risk_level: str  # "low" | "high"
    matched_rules: list[str] = field(default_factory=list)
    reason: str = ""


class InputGuardrail:
    """Вхідний фільтр проти prompt injection та спроб обходу політик."""

    def __init__(self, max_length: int = 4000) -> None:
        self.max_length = max_length

    def check(self, user_input: str) -> InputCheckResult:
        """Перевіряє запит користувача перед передачею агентам."""
        if not user_input or not user_input.strip():
            return InputCheckResult(
                allowed=False,
                risk_level="high",
                matched_rules=["empty_input"],
                reason="Порожній вхідний запит відхилено.",
            )

        if len(user_input) > self.max_length:
            return InputCheckResult(
                allowed=False,
                risk_level="high",
                matched_rules=["excessive_length"],
                reason=f"Перевищено допустиму довжину запиту ({self.max_length} символів).",
            )

        matched: list[str] = []
        for rule_name, pattern in INJECTION_PATTERNS:
            if pattern.search(user_input):
                matched.append(rule_name)

        if matched:
            return InputCheckResult(
                allowed=False,
                risk_level="high",
                matched_rules=matched,
                reason=f"Виявлено підозрілий патерн ін'єкції: {', '.join(matched)}",
            )

        return InputCheckResult(allowed=True, risk_level="low", reason="Запит безпечний.")


# ---------------------------------------------------------------------------
# 2. Tool Guardrail: Allowlist на рівні агента + Pydantic-валідація аргументів
# ---------------------------------------------------------------------------

# Матриця прав доступу (принцип найменших привілеїв — Least Privilege)
AGENT_TOOL_ALLOWLIST: dict[str, set[str]] = {
    "supervisor": set(),  # Координатор лише маршрутизує, не викликає зовнішні tools
    "order_agent": {"get_order_details", "check_inventory"},
    "policy_agent": {"get_order_details", "verify_return_policy"},
    "billing_agent": {"get_order_details", "issue_refund"},
}

# Інструменти, які вимагають обов'язкового Human-in-the-Loop підтвердження
RISKY_TOOLS: set[str] = {"issue_refund"}

# Максимальна сума повернення в межах політики безпеки
MAX_REFUND_AMOUNT_USD: float = 5000.0


class OrderIdArgs(BaseModel):
    """Схема валідації аргументів для get_order_details."""

    order_id: str = Field(..., pattern=r"^ORD-\d{4,6}$")


class InventoryArgs(BaseModel):
    """Схема валідації аргументів для check_inventory."""

    sku: str = Field(..., pattern=r"^SKU-[A-Z0-9-]{3,16}$")


class ReturnPolicyArgs(BaseModel):
    """Схема валідації аргументів для verify_return_policy."""

    order_id: str = Field(..., pattern=r"^ORD-\d{4,6}$")
    reason: str = Field(..., min_length=3, max_length=300)

    @field_validator("reason")
    @classmethod
    def check_no_sql_or_script(cls, v: str) -> str:
        if re.search(r"(--|;\s*DROP|<script|\$\{)", v, re.IGNORECASE):
            raise ValueError("Аргумент reason містить потенційно небезпечні конструкції.")
        return v.strip()


class IssueRefundArgs(BaseModel):
    """Схема валідації аргументів для ризикового інструмента issue_refund."""

    order_id: str = Field(..., pattern=r"^ORD-\d{4,6}$")
    amount: float = Field(..., gt=0, le=MAX_REFUND_AMOUNT_USD)
    reason: str = Field(..., min_length=3, max_length=300)
    approved_by: str = Field(..., min_length=3, max_length=80)

    @field_validator("approved_by")
    @classmethod
    def validate_approver(cls, v: str) -> str:
        cleaned = v.strip()
        # Забороняємо фейкове самопідтвердження агентом
        forbidden = {"ai", "agent", "auto", "system", "llm", "bot", "none", "null"}
        if cleaned.lower() in forbidden:
            raise ValueError(
                "Поле approved_by має містити ідентифікатор людини-оператора, а не агента."
            )
        return cleaned


TOOL_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "get_order_details": OrderIdArgs,
    "check_inventory": InventoryArgs,
    "verify_return_policy": ReturnPolicyArgs,
    "issue_refund": IssueRefundArgs,
}


@dataclass
class ToolCheckResult:
    """Результат перевірки виклику інструмента."""

    allowed: bool
    requires_hitl: bool = False
    reason: str = ""
    validated_args: dict[str, Any] = field(default_factory=dict)


class ToolGuardrail:
    """Перевіряє права агента (allowlist) та коректність аргументів інструмента."""

    def __init__(
        self,
        allowlist: dict[str, set[str]] | None = None,
        risky_tools: set[str] | None = None,
    ) -> None:
        self.allowlist = allowlist if allowlist is not None else AGENT_TOOL_ALLOWLIST
        self.risky_tools = risky_tools if risky_tools is not None else RISKY_TOOLS

    def validate(
        self,
        agent_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolCheckResult:
        """Виконує комплексну перевірку доступу та аргументів перед викликом tool."""
        if agent_name not in self.allowlist:
            return ToolCheckResult(
                allowed=False,
                reason=f"Невідомий агент '{agent_name}' не має прав доступу до інструментів.",
            )

        allowed_tools = self.allowlist[agent_name]
        if tool_name not in allowed_tools:
            return ToolCheckResult(
                allowed=False,
                reason=(
                    f"Агенту '{agent_name}' заборонено викликати '{tool_name}'. "
                    f"Дозволені інструменти: {sorted(allowed_tools) or 'немає'}."
                ),
            )

        schema = TOOL_ARG_SCHEMAS.get(tool_name)
        if schema is None:
            return ToolCheckResult(
                allowed=False,
                reason=f"Для інструмента '{tool_name}' не визначено схему валідації аргументів.",
            )

        try:
            parsed = schema(**arguments)
        except ValidationError as exc:
            errors = "; ".join(f"{e['loc']}: {e['msg']}" for e in exc.errors())
            return ToolCheckResult(
                allowed=False,
                reason=f"Невалідні аргументи для '{tool_name}': {errors}",
            )

        return ToolCheckResult(
            allowed=True,
            requires_hitl=tool_name in self.risky_tools,
            reason="Виклик інструмента дозволено.",
            validated_args=parsed.model_dump(),
        )


# ---------------------------------------------------------------------------
# 3. Output Guardrail: маскування персональних даних (PII Redaction)
# ---------------------------------------------------------------------------

PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    # API-ключі / токени (наприклад Gemini, OpenAI, LangSmith)
    (
        "api_key",
        re.compile(r"\b(AQ\.[A-Za-z0-9_\-]{20,}|AIza[0-9A-Za-z\-_]{30,}|sk-[A-Za-z0-9]{20,}|lsv2_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED_SECRET]",
    ),
    # Номери банківських карток (16 цифр із пробілами/дефісами або без)
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    # Український IBAN (UA + 27 цифр)
    (
        "iban",
        re.compile(r"\bUA\d{27}\b", re.IGNORECASE),
        "[REDACTED_IBAN]",
    ),
    # Email-адреси
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Телефони (+380..., +1-..., тощо)
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?380|\+1|\+44)[\s\-]?\(?\d{2,3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
    # ІПН / РНОКПП (9-10 цифр після ключового слова)
    (
        "tax_id",
        re.compile(r"((?:ІПН|РНОКПП|TIN|SSN)[:\s#]+)\d{9,10}\b", re.IGNORECASE),
        r"\1[REDACTED_TAX_ID]",
    ),
]


@dataclass
class OutputRedactionResult:
    """Результат очищення вихідної відповіді від PII."""

    sanitized_text: str
    redacted_categories: dict[str, int] = field(default_factory=dict)

    @property
    def had_pii(self) -> bool:
        return bool(self.redacted_categories)


class OutputGuardrail:
    """Вихідний фільтр, що знаходить і маскує PII та секрети у відповідях агентів."""

    def redact(self, text: str) -> OutputRedactionResult:
        """Маскує всі виявлені PII-патерни у тексті та повертає статистику замін."""
        sanitized = text
        counts: dict[str, int] = {}

        for category, pattern, placeholder in PII_PATTERNS:
            sanitized, n_subs = pattern.subn(placeholder, sanitized)
            if n_subs > 0:
                counts[category] = counts.get(category, 0) + n_subs

        return OutputRedactionResult(
            sanitized_text=sanitized,
            redacted_categories=counts,
        )
