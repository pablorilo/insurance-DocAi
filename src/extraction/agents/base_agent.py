# src/extraction/agents/base_agent.py
"""
Clase base para todos los agentes de extracción.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from pydantic import BaseModel

from src.extraction.llm_client import (
    get_llm_client,
    LLMProvider,
)


@dataclass
class ExtractionResult:
    """Resultado de una extracción de datos"""
    data: dict[str, Any]
    confidence: float
    raw_extractions: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_successful(self) -> bool:
        return self.confidence > 0.5 and len(self.errors) == 0

    @property
    def needs_review(self) -> bool:
        return self.confidence < 0.8 or len(self.warnings) > 0


class BaseExtractionAgent(ABC):
    """
    Clase base abstracta para agentes de extracción.

    Soporta tanto OpenAI como Anthropic. El proveedor se detecta
    automáticamente según las API keys disponibles, o se puede
    especificar explícitamente.

    Cada agente especializado debe implementar:
    - extract(): Extracción principal de datos
    - get_schema(): Retorna el schema Pydantic esperado
    - validate(): Validación específica del tipo de documento

    Ejemplo:
        # Auto-detectar proveedor
        agent = MiAgente()

        # Usar Anthropic explícitamente
        agent = MiAgente(provider=LLMProvider.ANTHROPIC)

        # Usar modelo específico
        agent = MiAgente(
            provider=LLMProvider.ANTHROPIC,
            model="claude-3-5-haiku-20241022"
        )
    """

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        model: Optional[str] = None,
        temperature: float = 0
    ):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.llm = get_llm_client(
            provider=provider,
            model=model,
            temperature=temperature
        )

    @abstractmethod
    async def extract(self, ocr_text: str, image: bytes) -> ExtractionResult:
        """
        Extrae datos del documento.

        Args:
            ocr_text: Texto extraído por OCR
            image: Imagen del documento en bytes

        Returns:
            ExtractionResult con los datos extraídos
        """
        pass

    @abstractmethod
    def get_schema(self) -> type[BaseModel]:
        """Retorna el schema Pydantic para este tipo de documento"""
        pass

    def validate(self, data: dict) -> list[str]:
        """
        Valida los datos extraídos.

        Args:
            data: Diccionario con los datos extraídos

        Returns:
            Lista de errores de validación (vacía si todo OK)
        """
        schema = self.get_schema()
        try:
            schema(**data)
            return []
        except Exception as e:
            return [str(e)]

    def _calculate_base_confidence(
        self, data: dict, required_fields: list[str]
    ) -> float:
        """
        Calcula confianza base según completitud de campos requeridos.

        Args:
            data: Datos extraídos
            required_fields: Lista de campos requeridos

        Returns:
            Score de confianza entre 0 y 1
        """
        if not required_fields:
            return 1.0

        present = sum(1 for f in required_fields if data.get(f) is not None)
        return present / len(required_fields)
