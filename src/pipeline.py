# src/pipeline.py
"""
Pipeline completo de procesamiento de documentos.
Une OCR, Clasificación y Extracción en un flujo simple.

Uso desde API:
    pipeline = DocumentPipeline()
    result = await pipeline.process_bytes(content, "application/pdf", "factura.pdf")

Uso local:
    result = await process_document("data/raw/factura.pdf")
"""

import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
import cv2
import numpy as np

from src.ingestion.ocr_engine import MultiEngineOCR
from src.classification.classifier import (
    MultimodalDocumentClassifier,
    DocumentType,
)
from src.extraction.orchestrator import DocumentExtractionOrchestrator


@dataclass
class ProcessingResult:
    """Resultado completo del procesamiento de un documento."""
    # Metadata
    filename: str
    file_size: int

    # OCR
    ocr_text: str
    ocr_confidence: float
    ocr_engine: str

    # Clasificación
    document_type: DocumentType
    classification_confidence: float

    # Extracción
    extracted_data: dict
    extraction_confidence: float
    extraction_method: str  # "ocr_text" o "direct_vision"

    # Validación
    errors: list[str]
    needs_review: bool

    # Estado
    success: bool
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        """Convierte a diccionario para respuestas JSON de la API."""
        data = asdict(self)
        data["document_type"] = self.document_type.value
        return data


class DocumentPipeline:
    """
    Pipeline unificado para procesar documentos de seguros.

    Flujo: Bytes/Archivo → OCR → Clasificación → Extracción → Validación

    Uso desde API:
        pipeline = DocumentPipeline()
        result = await pipeline.process_bytes(content, "image/png", "doc.png")

    Uso local/demo:
        result = await pipeline.process_file("data/raw/factura.pdf")
    """

    def __init__(self):
        self.ocr = MultiEngineOCR()
        self.classifier = MultimodalDocumentClassifier(use_api=False)
        self._orchestrator = None  # Lazy init

        # Umbral de confianza OCR para usar visión directa
        self.ocr_confidence_threshold = 0.70

    @property
    def orchestrator(self) -> DocumentExtractionOrchestrator:
        """Inicializa el orchestrator solo cuando se necesita (requiere API key)."""
        if self._orchestrator is None:
            self._orchestrator = DocumentExtractionOrchestrator()
        return self._orchestrator

    async def process_bytes(
        self,
        content: bytes,
        content_type: str,
        filename: str = "document"
    ) -> ProcessingResult:
        """
        Procesa un documento desde bytes (para uso desde API).

        Args:
            content: Contenido del archivo en bytes
            content_type: MIME type (application/pdf, image/png, image/jpeg)
            filename: Nombre del archivo (opcional)

        Returns:
            ProcessingResult con todos los datos del procesamiento
        """
        # Determinar extensión desde content_type
        ext_map = {
            "application/pdf": ".pdf",
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/tiff": ".tiff",
        }
        suffix = ext_map.get(content_type, ".png")

        return await self._process(content, suffix, filename, len(content))

    async def process_file(self, filepath: str | Path) -> ProcessingResult:
        """
        Procesa un archivo desde disco (para uso local/demo).

        Args:
            filepath: Ruta al archivo

        Returns:
            ProcessingResult con todos los datos del procesamiento
        """
        filepath = Path(filepath)
        content = filepath.read_bytes()
        return await self._process(
            content,
            filepath.suffix.lower(),
            filepath.name,
            filepath.stat().st_size
        )

    async def _process(
        self,
        content: bytes,
        suffix: str,
        filename: str,
        file_size: int
    ) -> ProcessingResult:
        """Lógica común de procesamiento."""
        result = ProcessingResult(
            filename=filename,
            file_size=file_size,
            ocr_text="",
            ocr_confidence=0.0,
            ocr_engine="",
            document_type=DocumentType.OTROS,
            classification_confidence=0.0,
            extracted_data={},
            extraction_confidence=0.0,
            extraction_method="",
            errors=[],
            needs_review=True,
            success=False
        )

        try:
            # 1. Cargar imagen
            image = self._load_image(content, suffix)

            # 2. OCR
            ocr_result = await self.ocr.extract_text(image)
            result.ocr_text = ocr_result.text
            result.ocr_confidence = ocr_result.confidence
            result.ocr_engine = ocr_result.engine_used

            # 3. Clasificación
            classification = self.classifier._quick_text_classification(ocr_result.text)
            if classification:
                result.document_type = classification.document_type
                result.classification_confidence = classification.confidence

            # 4. Extracción (si hay API key)
            if self._has_api_key():
                extraction = await self.orchestrator.process_document(
                    image=content,
                    ocr_text=ocr_result.text,
                    doc_type=result.document_type,
                    ocr_confidence=ocr_result.confidence
                )

                if extraction:
                    result.extracted_data = extraction.get("data", {})
                    result.extraction_confidence = extraction.get("confidence", 0.0)
                    result.extraction_method = extraction.get("extraction_method", "")
                    result.errors = extraction.get("errors", [])
                    result.needs_review = extraction.get("needs_review", True)
            else:
                result.errors.append("No API key configured (ANTHROPIC_API_KEY or OPENAI_API_KEY)")

            result.success = True

        except Exception as e:
            result.error_message = str(e)
            result.errors.append(str(e))

        return result

    def _load_image(self, content: bytes, suffix: str) -> np.ndarray:
        """Carga una imagen desde bytes."""
        if suffix == ".pdf":
            from pdf2image import convert_from_bytes
            images = convert_from_bytes(content)
            return np.array(images[0])
        else:
            nparr = np.frombuffer(content, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    def _has_api_key(self) -> bool:
        """Verifica si hay API key configurada."""
        return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))


# Funciones de conveniencia
async def process_document(filepath: str | Path) -> ProcessingResult:
    """
    Procesa un documento desde archivo (uso local).

    Ejemplo:
        result = await process_document("data/raw/factura.pdf")
        print(result.extracted_data)
    """
    pipeline = DocumentPipeline()
    return await pipeline.process_file(filepath)


async def process_document_bytes(
    content: bytes,
    content_type: str,
    filename: str = "document"
) -> ProcessingResult:
    """
    Procesa un documento desde bytes (uso API).

    Ejemplo:
        result = await process_document_bytes(file_bytes, "image/png", "dni.png")
        return result.to_dict()
    """
    pipeline = DocumentPipeline()
    return await pipeline.process_bytes(content, content_type, filename)
