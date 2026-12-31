"""Reusable RAG duplicate bug detector."""
from .index import BugIndex, load_bugs
from .llm import OllamaClient, OllamaError
from .pipeline import DuplicateDetector, results_to_frame

__all__ = ["BugIndex", "load_bugs", "OllamaClient", "OllamaError",
           "DuplicateDetector", "results_to_frame"]
