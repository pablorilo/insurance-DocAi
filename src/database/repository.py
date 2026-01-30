# src/database/repository.py
"""
Repositorio para operaciones CRUD de documentos.
"""

from datetime import datetime, date
from decimal import Decimal
from typing import Optional, Any
from sqlalchemy.orm import Session

from src.database.models import DocumentResult
from src.pipeline import ProcessingResult


def _serialize_for_json(obj: Any) -> Any:
    """Convierte objetos no serializables a tipos JSON compatibles."""
    if isinstance(obj, dict):
        return {k: _serialize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_serialize_for_json(item) for item in obj]
    elif isinstance(obj, (date, datetime)):
        return obj.isoformat()
    elif isinstance(obj, Decimal):
        return float(obj)
    else:
        return obj


class DocumentRepository:
    """Repositorio para gestionar documentos procesados."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, task_id: str, filename: str, content_type: str = None) -> DocumentResult:
        """Crea un nuevo registro de documento."""
        doc = DocumentResult(
            id=task_id,
            filename=filename,
            content_type=content_type,
            status="pending",
            progress=0,
        )
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def get(self, task_id: str) -> Optional[DocumentResult]:
        """Obtiene un documento por su ID."""
        return self.db.query(DocumentResult).filter(DocumentResult.id == task_id).first()

    def update_status(self, task_id: str, status: str, progress: int = None):
        """Actualiza el estado de un documento."""
        doc = self.get(task_id)
        if doc:
            doc.status = status
            if progress is not None:
                doc.progress = progress
            doc.updated_at = datetime.utcnow()
            self.db.commit()

    def save_result(
        self,
        task_id: str,
        result: ProcessingResult,
        processing_time_ms: float
    ):
        """Guarda el resultado completo del procesamiento."""
        doc = self.get(task_id)
        if not doc:
            return

        doc.status = "completed"
        doc.progress = 100
        doc.file_size = result.file_size

        # OCR
        doc.ocr_text = result.ocr_text
        doc.ocr_confidence = result.ocr_confidence
        doc.ocr_engine = result.ocr_engine

        # Clasificación
        doc.document_type = result.document_type.value
        doc.classification_confidence = result.classification_confidence

        # Extracción (serializar para JSON)
        doc.extracted_data = _serialize_for_json(result.extracted_data)
        doc.extraction_confidence = result.extraction_confidence
        doc.extraction_method = result.extraction_method

        # Validación
        doc.validation_errors = result.errors
        doc.needs_review = result.needs_review

        # Timestamps
        doc.completed_at = datetime.utcnow()
        doc.processing_time_ms = processing_time_ms

        self.db.commit()

    def save_error(self, task_id: str, error: str, processing_time_ms: float):
        """Guarda un error de procesamiento."""
        doc = self.get(task_id)
        if doc:
            doc.status = "failed"
            doc.error_message = error
            doc.completed_at = datetime.utcnow()
            doc.processing_time_ms = processing_time_ms
            self.db.commit()

    def list_recent(self, limit: int = 50) -> list[DocumentResult]:
        """Lista los documentos más recientes."""
        return (
            self.db.query(DocumentResult)
            .order_by(DocumentResult.created_at.desc())
            .limit(limit)
            .all()
        )

    def list_by_status(self, status: str, limit: int = 50) -> list[DocumentResult]:
        """Lista documentos por estado."""
        return (
            self.db.query(DocumentResult)
            .filter(DocumentResult.status == status)
            .order_by(DocumentResult.created_at.desc())
            .limit(limit)
            .all()
        )

    def delete(self, task_id: str) -> bool:
        """Elimina un documento."""
        doc = self.get(task_id)
        if doc:
            self.db.delete(doc)
            self.db.commit()
            return True
        return False
