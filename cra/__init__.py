"""CRA — مساعد ذكاء اصطناعي عام أصلي، تسجيل الدخول بجوجل فقط."""
from .app import Assistant, ToolOutcome, TurnResult, build_assistant

__all__ = ["Assistant", "ToolOutcome", "TurnResult", "build_assistant"]
__version__ = "0.1.0"
