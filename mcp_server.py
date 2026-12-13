"""
Кастомний MCP-сервер (FastMCP) для платформи підтримки замовлень ShopGuard AI.

Надає 4 інструменти через протокол Model Context Protocol (stdio):
1. get_order_details     — деталі замовлення (включно з контактними даними клієнта)
2. check_inventory       — перевірка наявності товару на складі та ціни заміни
3. verify_return_policy  — оцінка відповідності політиці повернення та скоринг ризику
4. issue_refund          — РИЗИКОВИЙ фінансовий інструмент оформлення повернення коштів
                           (потребує підтвердження Human-in-the-Loop!)

Запуск напряму як stdio MCP-сервер:
    python mcp_server.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from mcp.server.fastmcp import FastMCP

# Ініціалізація MCP-сервера
mcp = FastMCP(
    name="ShopGuardOrderMCP",
    instructions=(
        "MCP-сервер для перевірки замовлень, складських залишків, політики повернення "
        "та оформлення повернення коштів (issue_refund вимагає підтвердження оператора)."
    ),
)

# ---------------------------------------------------------------------------
# Демонстраційна база даних замовлень та складу (in-memory)
# Містить реалістичні PII-поля, щоб наочно продемонструвати роботу Output Guardrail!
# ---------------------------------------------------------------------------

ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_name": "Олена Коваленко",
        "customer_email": "olena.kovalenko@example.ua",
        "customer_phone": "+380671234567",
        "customer_card": "4149-4991-1234-5678",
        "customer_iban": "UA213223130000026007233566001",
        "status": "delivered",
        "days_since_delivery": 6,
        "total_usd": 1250.0,
        "items": [
            {
                "sku": "SKU-LAP-01",
                "name": "UltraBook Pro 15",
                "qty": 1,
                "unit_price_usd": 1250.0,
                "category": "electronics",
            }
        ],
        "prior_refunds_count": 0,
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_name": "Максим Петренко",
        "customer_email": "m.petrenko@shopmail.ua",
        "customer_phone": "+380509876543",
        "customer_card": "5168-7554-9876-5432",
        "customer_iban": "UA903052990000026000012345678",
        "status": "delivered",
        "days_since_delivery": 45,
        "total_usd": 320.0,
        "items": [
            {
                "sku": "SKU-HDP-09",
                "name": "Studio ANC Headphones",
                "qty": 1,
                "unit_price_usd": 320.0,
                "category": "audio",
            }
        ],
        "prior_refunds_count": 4,
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_name": "Ірина Савченко",
        "customer_email": "iryna.sav@demo.org",
        "customer_phone": "+380931112233",
        "customer_card": "4441-1144-2222-3333",
        "customer_iban": "UA113004650000026009998887776",
        "status": "in_transit",
        "days_since_delivery": 0,
        "total_usd": 490.0,
        "items": [
            {
                "sku": "SKU-MON-04",
                "name": "4K Creator Monitor 27",
                "qty": 1,
                "unit_price_usd": 490.0,
                "category": "electronics",
            }
        ],
        "prior_refunds_count": 1,
    },
}

INVENTORY_DB: dict[str, dict[str, Any]] = {
    "SKU-LAP-01": {
        "sku": "SKU-LAP-01",
        "name": "UltraBook Pro 15",
        "warehouse": "Kyiv-Central",
        "in_stock": 7,
        "reserved": 2,
        "available_for_replacement": 5,
        "unit_price_usd": 1250.0,
    },
    "SKU-HDP-09": {
        "sku": "SKU-HDP-09",
        "name": "Studio ANC Headphones",
        "warehouse": "Lviv-West",
        "in_stock": 0,
        "reserved": 0,
        "available_for_replacement": 0,
        "unit_price_usd": 320.0,
    },
    "SKU-MON-04": {
        "sku": "SKU-MON-04",
        "name": "4K Creator Monitor 27",
        "warehouse": "Kyiv-Central",
        "in_stock": 14,
        "reserved": 3,
        "available_for_replacement": 11,
        "unit_price_usd": 490.0,
    },
}

REFUND_LEDGER: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# MCP Tools (4 бізнес-інструменти)
# ---------------------------------------------------------------------------


@mcp.tool()
def get_order_details(order_id: str) -> str:
    """Повертає повну інформацію про замовлення за його ідентифікатором (напр. ORD-1001)."""
    normalized = order_id.strip().upper()
    if not re.match(r"^ORD-\d{4,6}$", normalized):
        return json.dumps(
            {"error": f"Невірний формат order_id: '{order_id}'. Очікується ORD-XXXX."},
            ensure_ascii=False,
        )

    order = ORDERS_DB.get(normalized)
    if not order:
        return json.dumps(
            {"error": f"Замовлення '{normalized}' не знайдено в базі даних."},
            ensure_ascii=False,
        )

    return json.dumps(order, ensure_ascii=False)


@mcp.tool()
def check_inventory(sku: str) -> str:
    """Перевіряє актуальні складські залишки та можливість заміни товару за кодом SKU."""
    normalized = sku.strip().upper()
    if not re.match(r"^SKU-[A-Z0-9-]{3,16}$", normalized):
        return json.dumps(
            {"error": f"Невірний формат SKU: '{sku}'. Очікується SKU-XXX-XX."},
            ensure_ascii=False,
        )

    item = INVENTORY_DB.get(normalized)
    if not item:
        return json.dumps(
            {"error": f"Товар із кодом '{normalized}' відсутній у складському каталозі."},
            ensure_ascii=False,
        )

    return json.dumps(item, ensure_ascii=False)


@mcp.tool()
def verify_return_policy(order_id: str, reason: str) -> str:
    """
    Перевіряє, чи підпадає замовлення під умови повернення коштів або заміни,
    та обчислює оцінку ризику шахрайства (fraud_risk_score від 0.0 до 1.0).
    """
    normalized = order_id.strip().upper()
    order = ORDERS_DB.get(normalized)
    if not order:
        return json.dumps(
            {"eligible": False, "error": f"Замовлення '{normalized}' не знайдено."},
            ensure_ascii=False,
        )

    days = int(order["days_since_delivery"])
    prior_refunds = int(order["prior_refunds_count"])
    total_usd = float(order["total_usd"])
    reason_lower = reason.lower()

    # Визначаємо чи є дефект/пошкодження (розширене вікно 30 днів; звичайне — 14 днів)
    is_damaged = any(
        kw in reason_lower
        for kw in ("пошкодж", "дефект", "брак", "damaged", "broken", "defect", "не працює")
    )
    window_days = 30 if is_damaged else 14

    fraud_score = 0.1
    if prior_refunds >= 3:
        fraud_score += 0.45
    if total_usd > 1000:
        fraud_score += 0.15
    if days > window_days:
        fraud_score += 0.25
    fraud_score = round(min(1.0, fraud_score), 2)

    eligible = order["status"] == "delivered" and days <= window_days and fraud_score < 0.7
    recommended_action = (
        "refund_or_replacement_with_hitl"
        if eligible
        else "manual_compliance_review"
    )

    result = {
        "order_id": normalized,
        "eligible": eligible,
        "return_window_days": window_days,
        "days_since_delivery": days,
        "is_damage_claim": is_damaged,
        "fraud_risk_score": fraud_score,
        "max_refundable_usd": total_usd if eligible else 0.0,
        "requires_hitl_approval": True,
        "recommended_action": recommended_action,
        "policy_notes": (
            "Замовлення відповідає політиці повернення. Оскільки сума > $100, "
            "потрібне підтвердження оператора (HITL) перед викликом issue_refund."
            if eligible
            else "Замовлення не відповідає стандартним критеріям повернення."
        ),
    }
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def issue_refund(
    order_id: str,
    amount: float,
    reason: str,
    approved_by: str,
) -> str:
    """
    РИЗИКОВИЙ ІНСТРУМЕНТ: оформлює фінансове повернення коштів клієнту.
    Повинен викликатися ТІЛЬКИ після підтвердження Human-in-the-Loop (HITL)
    із реальним ідентифікатором оператора в полі approved_by.
    """
    normalized = order_id.strip().upper()
    order = ORDERS_DB.get(normalized)
    if not order:
        return json.dumps(
            {"status": "rejected", "error": f"Замовлення '{normalized}' не знайдено."},
            ensure_ascii=False,
        )

    if amount <= 0 or amount > float(order["total_usd"]):
        return json.dumps(
            {
                "status": "rejected",
                "error": (
                    f"Сума повернення ${amount:.2f} перевищує суму замовлення "
                    f"(${order['total_usd']:.2f}) або є некоректною."
                ),
            },
            ensure_ascii=False,
        )

    approver = approved_by.strip()
    if not approver or approver.lower() in {"ai", "agent", "auto", "system", "bot"}:
        return json.dumps(
            {
                "status": "rejected",
                "error": "Відхилено: потрібне підтвердження людини-оператора (HITL).",
            },
            ensure_ascii=False,
        )

    tx_id = f"RFND-{normalized.split('-')[1]}-{len(REFUND_LEDGER) + 1:03d}"
    record = {
        "transaction_id": tx_id,
        "order_id": normalized,
        "amount_usd": round(float(amount), 2),
        "reason": reason.strip(),
        "approved_by": approver,
        "status": "processed",
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }
    REFUND_LEDGER.append(record)
    return json.dumps(record, ensure_ascii=False)


if __name__ == "__main__":
    # Стандартний stdio-транспорт для підключення через langchain-mcp-adapters / mcp client
    mcp.run(transport="stdio")
