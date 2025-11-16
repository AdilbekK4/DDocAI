from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]


# Новый формат ответа - словарь для гибкости
DocumentResponse = Dict[str, Any]  # Формат: {filename: {page_N: {...}}}

