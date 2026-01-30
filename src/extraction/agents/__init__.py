# src/extraction/agents/__init__.py
"""
Agentes especializados para extracción de datos de documentos.
"""

from src.extraction.agents.base_agent import BaseExtractionAgent, ExtractionResult
from src.extraction.agents.dni_agent import DNIAgent
from src.extraction.agents.factura_agent import FacturaAgent
from src.extraction.agents.permiso_conducir_agent import PermisoAgent

__all__ = [
    "BaseExtractionAgent",
    "ExtractionResult",
    "DNIAgent",
    "FacturaAgent",
    "PermisoAgent",
]
