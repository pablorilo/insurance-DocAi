# src/ingestion/__init__.py
"""
Módulo de ingesta y OCR de documentos.
"""

from src.ingestion.ocr_engine import (
    OCREngine,
    OCRResult,
    MultiEngineOCR,
    TesseractEngine,
    EasyOCREngine,
)

__all__ = [
    "OCREngine",
    "OCRResult",
    "MultiEngineOCR",
    "TesseractEngine",
    "EasyOCREngine",
]



