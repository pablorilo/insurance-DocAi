# src/classification/__init__.py
"""
Módulo de clasificación de documentos.
"""

from src.classification.classifier import (
    DocumentType,
    ClassificationResult,
    MultimodalDocumentClassifier,
)

__all__ = [
    "DocumentType",
    "ClassificationResult", 
    "MultimodalDocumentClassifier",
]



