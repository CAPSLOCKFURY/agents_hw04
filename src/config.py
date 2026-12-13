"""
Модуль конфігурації проєкту ShopGuard AI.

Завантажує змінні середовища з файлу .env (GEMINI_API_KEY, GEMINI_MODEL,
параметри LangSmith tracing) та надає хелпери для ініціалізації LLM-клієнтів.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Корінь проєкту
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = PROJECT_ROOT / "traces"
MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server.py"

# Завантажуємо змінні середовища з .env у корені проєкту
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class AppConfig:
    """Типізована конфігурація застосунку."""

    gemini_api_key: str
    gemini_model: str
    langsmith_tracing: bool
    langsmith_api_key: str
    langsmith_project: str
    langsmith_endpoint: str


def load_config() -> AppConfig:
    """Зчитує та валідує конфігурацію зі змінних середовища (.env)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if not api_key:
        raise ValueError(
            "Не знайдено GEMINI_API_KEY у .env або змінних середовища. "
            "Скопіюйте .env.example у .env та вкажіть ключ."
        )

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    ls_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    ls_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true" and bool(ls_key)
    ls_project = os.getenv("LANGSMITH_PROJECT", "agents-hw04-shopguard-mas").strip()
    ls_endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()

    # Налаштовуємо стандартні змінні середовища LangSmith, якщо ключ передано
    if ls_enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = ls_key
        os.environ["LANGSMITH_PROJECT"] = ls_project
        os.environ["LANGSMITH_ENDPOINT"] = ls_endpoint
    else:
        # Вимикаємо відправку в хмару без ключа, щоб не було зайвих 401-помилок;
        # локальний JSON-трейсинг записує всі spans у traces/*.json.
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=model,
        langsmith_tracing=ls_enabled,
        langsmith_api_key=ls_key,
        langsmith_project=ls_project,
        langsmith_endpoint=ls_endpoint,
    )
