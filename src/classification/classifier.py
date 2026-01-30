# src/classification/classifier.py
"""
Clasificador de documentos usando OpenAI GPT-4 Vision.
Versión ligera sin dependencias de PyTorch.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional
import base64
from openai import AsyncOpenAI


class DocumentType(Enum):
    FACTURA = "factura"
    DNI = "dni"
    PERMISO_CONDUCIR = "permiso_conducir"
    OTROS = "otros"


@dataclass
class ClassificationResult:
    document_type: DocumentType
    confidence: float
    all_probabilities: dict[str, float]
    features_used: str  # "text", "vision", "multimodal"


class MultimodalDocumentClassifier:
    """
    Clasificador de documentos usando LLM.
    Combina análisis visual y textual para clasificar documentos.
    Puede funcionar sin API usando solo patrones de texto.
    """

    def __init__(self, model: str = "gpt-4o-mini", use_api: bool = True):
        self.model = model
        self.use_api = use_api
        self.client = None

        if use_api:
            try:
                self.client = AsyncOpenAI()
            except Exception:
                self.use_api = False
                print("OpenAI API no disponible. Usando clasificacion por patrones.")

        # Patrones de texto para clasificación rápida (sin LLM)
        # Incluyen variaciones para OCR de baja calidad
        self.text_patterns = {
            DocumentType.DNI: [
                "documento nacional", "dni", "válido hasta",
                "documento de identidad", "idesp", "españa",
                "espana", "reino de esp", "nacimiento", "validez",
                "apellido", "nombre", "sexo", "nacionalidad",
                "reino", "espanña", "esp", "identidad"
            ],
            DocumentType.PERMISO_CONDUCIR: [
                "permiso de conducir", "permiso de conducción",
                "driving licence", "categoría", "clase b",
                "permiso", "conducir", "conduccion", "carnet",
                "dgt", "licencia"
            ],
            DocumentType.FACTURA: [
                "factura", "importe total", "base imponible",
                "iva", "nif", "cif", "invoice", "total",
                "subtotal", "precio", "cantidad", "importe",
                "taller", "reparación", "presupuesto"
            ],
        }

    async def classify(
        self,
        image: bytes,
        ocr_text: str,
        use_vision: bool = True
    ) -> ClassificationResult:
        """
        Clasifica el documento usando análisis de texto y/o visión.

        Args:
            image: Imagen del documento en bytes
            ocr_text: Texto extraído por OCR
            use_vision: Si usar GPT-4 Vision para clasificación

        Returns:
            ClassificationResult con el tipo detectado
        """
        # 1. Intentar clasificación rápida por patrones
        quick_result = self._quick_text_classification(ocr_text)
        if quick_result and quick_result.confidence > 0.85:
            return quick_result

        # 2. Clasificación con LLM (solo si API disponible)
        if not self.use_api or not self.client:
            # Sin API, devolver resultado de patrones o "otros"
            return quick_result or ClassificationResult(
                document_type=DocumentType.OTROS,
                confidence=0.3,
                all_probabilities={"otros": 0.3},
                features_used="text_patterns_only"
            )

        if use_vision and image:
            return await self._vision_classification(image, ocr_text)
        else:
            return await self._text_classification(ocr_text)

    def _quick_text_classification(
        self,
        text: str
    ) -> Optional[ClassificationResult]:
        """Clasificación rápida basada en keywords (sin LLM)"""
        text_lower = text.lower()

        scores = {}
        for doc_type, patterns in self.text_patterns.items():
            # Contar matches (número de patrones encontrados)
            matches = sum(1 for p in patterns if p in text_lower)
            # Score basado en matches absolutos + proporción
            proportion = matches / len(patterns) if patterns else 0
            scores[doc_type] = matches * 0.15 + proportion

        if not scores or max(scores.values()) < 0.15:
            return None

        best_type = max(scores, key=scores.get)
        confidence = min(scores[best_type], 0.95)

        # Si hay al menos 1 match, considerar válido
        if confidence >= 0.15:
            return ClassificationResult(
                document_type=best_type,
                confidence=confidence,
                all_probabilities={k.value: v for k, v in scores.items()},
                features_used="text_patterns"
            )
        return None

    async def _vision_classification(
        self,
        image: bytes,
        ocr_text: str
    ) -> ClassificationResult:
        """Clasificación usando GPT-4 Vision"""

        image_b64 = base64.b64encode(image).decode()

        system_prompt = """Eres un experto clasificador de documentos de seguros.

Tipos de documentos:
1. dni - Documento Nacional de Identidad español
2. permiso_conducir - Permiso/Carnet de conducir
3. factura - Facturas, tickets, recibos
4. otros - Cualquier otro documento

Responde SOLO con JSON:
{"tipo": "nombre_tipo", "confianza": 0.95, "razon": "explicación"}"""

        ocr_preview = ocr_text[:1000]
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {
                        "type": "text",
                        "text": f"Clasifica este documento. OCR:\n{ocr_preview}"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    }
                ]}
            ],
            max_tokens=150,
            temperature=0
        )

        return self._parse_llm_response(
            response.choices[0].message.content,
            "vision"
        )

    async def _text_classification(self, ocr_text: str) -> ClassificationResult:
        """Clasificación usando solo texto (sin imagen)"""

        system_prompt = """Eres un experto clasificador de documentos de seguros.

Tipos de documentos:
1. dni - Documento Nacional de Identidad
2. permiso_conducir - Permiso de conducir
3. factura - Facturas, tickets, recibos
4. otros - Cualquier otro documento

Responde SOLO con JSON:
{"tipo": "nombre_tipo", "confianza": 0.95, "razon": "explicación"}"""

        ocr_preview = ocr_text[:2000]
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Clasifica:\n\n{ocr_preview}"}
            ],
            max_tokens=150,
            temperature=0
        )

        return self._parse_llm_response(
            response.choices[0].message.content,
            "text"
        )

    def _parse_llm_response(
        self,
        content: str,
        method: str
    ) -> ClassificationResult:
        """Parsea la respuesta del LLM"""
        import json

        try:
            # Limpiar respuesta
            content = content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            data = json.loads(content)
            tipo = data.get("tipo", "otros")
            confianza = float(data.get("confianza", 0.5))

            # Mapear a enum
            try:
                doc_type = DocumentType(tipo)
            except ValueError:
                doc_type = DocumentType.OTROS
                confianza *= 0.5

            return ClassificationResult(
                document_type=doc_type,
                confidence=confianza,
                all_probabilities={tipo: confianza},
                features_used=method
            )

        except (json.JSONDecodeError, KeyError, TypeError):
            return ClassificationResult(
                document_type=DocumentType.OTROS,
                confidence=0.3,
                all_probabilities={"otros": 0.3},
                features_used=method
            )
