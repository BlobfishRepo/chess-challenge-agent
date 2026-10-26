"""Natural-language challenge translation, independent of optional ML libraries."""

from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult
from chess_app.nlp.templates import TemplateTranslator

__all__ = ["GRAMMAR_VERSION", "TranslationResult", "TemplateTranslator"]
