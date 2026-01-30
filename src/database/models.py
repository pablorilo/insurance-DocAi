# src/database/models.py
"""
Modelos SQLAlchemy para persistencia de resultados.
"""

from datetime import datetime
from sqlalchemy import (
    Column, String, Float, Boolean, DateTime, Text, JSON
)
from sqlalchemy.orm import declarative_base


Base = declarative_base()


class DocumentResult(Base):
    """Resultado del procesamiento de un documento."""

    __tablename__ = "document_results"

    # Identificador
    id = Column(String(36), primary_key=True)

    # Metadata del archivo
    filename = Column(String(255), nullable=False)
    file_size = Column(Float, default=0)
    content_type = Column(String(100))

    # Estado del procesamiento
    status = Column(String(20), default="pending")  # pending, processing, completed, failed
    progress = Column(Float, default=0)

    # Resultados OCR
    ocr_text = Column(Text, default="")
    ocr_confidence = Column(Float, default=0)
    ocr_engine = Column(String(50))

    # Clasificación
    document_type = Column(String(50))
    classification_confidence = Column(Float, default=0)

    # Extracción
    extracted_data = Column(JSON, default=dict)
    extraction_confidence = Column(Float, default=0)
    extraction_method = Column(String(50))  # "ocr_text" o "direct_vision"

    # Validación
    validation_errors = Column(JSON, default=list)
    needs_review = Column(Boolean, default=True)

    # Errores
    error_message = Column(Text)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    completed_at = Column(DateTime)

    # Tiempo de procesamiento (ms)
    processing_time_ms = Column(Float)

    def to_dict(self) -> dict:
        """Convierte a diccionario para respuestas JSON."""
        return {
            "id": self.id,
            "filename": self.filename,
            "file_size": self.file_size,
            "status": self.status,
            "progress": self.progress,
            "document_type": self.document_type,
            "extracted_data": self.extracted_data or {},
            "confidence": {
                "ocr": self.ocr_confidence,
                "classification": self.classification_confidence,
                "extraction": self.extraction_confidence,
            },
            "extraction_method": self.extraction_method,
            "validation_errors": self.validation_errors or [],
            "needs_review": self.needs_review,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "processing_time_ms": self.processing_time_ms,
        }
