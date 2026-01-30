# src/extraction/agents/permiso_conducir_agent.py
"""Agente especializado en extracción de permisos de conducir españoles."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from typing import Optional
from datetime import date
import base64

from src.extraction.agents.base_agent import BaseExtractionAgent, ExtractionResult
from src.extraction.llm_client import LLMProvider


class CategoriaPermiso(BaseModel):
    """Datos de una categoría del permiso"""
    categoria: str = Field(
        ...,
        description="Tipo de categoría (AM, A1, A2, A, B, C1, C, D1, D, BE)"
    )
    fecha_expedicion: Optional[date] = None
    fecha_validez: Optional[date] = None
    restricciones: Optional[str] = None


class DatosPermisoConducir(BaseModel):
    """Schema de un permiso de conducir español (formato tarjeta UE)"""

    # Datos personales - Cara frontal
    apellidos: str = Field(
        ...,
        description="APELLIDOS del titular. Campo 1. Ej: 'GARCIA LOPEZ'"
    )
    nombre: str = Field(
        ...,
        description="NOMBRE del titular. Campo 2. Ej: 'JUAN ANTONIO'"
    )
    fecha_nacimiento: date = Field(
        ...,
        description="FECHA NACIMIENTO. Campo 3. Formato: YYYY-MM-DD"
    )
    lugar_nacimiento: Optional[str] = Field(
        None,
        description="Lugar de nacimiento"
    )

    # Datos de expedición
    fecha_expedicion: date = Field(
        ...,
        description="FECHA EXPEDICION. Campo 4a. Formato: YYYY-MM-DD"
    )
    fecha_validez: date = Field(
        ...,
        description="FECHA VALIDEZ. Campo 4b. Formato: YYYY-MM-DD"
    )
    autoridad_expedidora: Optional[str] = Field(
        None,
        description="Autoridad expedidora. Campo 4c. Ej: 'DGT MADRID'"
    )

    # Identificación
    numero_permiso: str = Field(
        ...,
        description="NUMERO PERMISO. Campo 5. Es el DNI/NIE del titular"
    )

    # Domicilio - Cara trasera
    domicilio: Optional[str] = Field(
        None,
        description="Domicilio del titular. Campo 8"
    )

    # Categorías
    categorias: list[CategoriaPermiso] = Field(
        default_factory=list,
        description="Categorías habilitadas (AM, A1, A2, A, B, BE, C1, C)"
    )

    # Restricciones
    restricciones: Optional[str] = Field(
        None,
        description="Códigos de restricción. Campo 12. Ej: 01=gafas"
    )

    # Campos adicionales
    dni_titular: Optional[str] = Field(
        None,
        description="DNI si aparece separado"
    )
    nacionalidad: str = Field(default="ESP")


class PermisoAgent(BaseExtractionAgent):
    """Agente especializado en extracción de permisos de conducir."""

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        model: Optional[str] = None
    ):
        super().__init__(provider=provider, model=model)
        self.parser = PydanticOutputParser(pydantic_object=DatosPermisoConducir)

        self.extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """Eres un experto en permisos de conducir españoles.

Estructura del permiso (formato UE):
- Campo 1: Apellidos
- Campo 2: Nombre
- Campo 3: Fecha y lugar de nacimiento
- Campo 4a: Fecha de expedición
- Campo 4b: Fecha de validez
- Campo 4c: Autoridad expedidora (DGT)
- Campo 5: Número del permiso (DNI/NIE)
- Campo 8: Domicilio
- Campo 9: Categorías habilitadas
- Campo 12: Restricciones

Categorías: AM, A1, A2, A, B, C1, C, D1, D, BE, CE, DE

Reglas:
1. Número de permiso = DNI/NIE del titular
2. Fechas en formato YYYY-MM-DD
3. Si no puedes determinar un campo: null

{format_instructions}
"""),
            ("human", """Extrae los datos del siguiente permiso:

{ocr_text}

Responde SOLO con el JSON estructurado.""")
        ])

    async def extract(
        self,
        ocr_text: str,
        image: bytes = None,
        use_vision: bool = False
    ) -> ExtractionResult:
        """Extrae datos del permiso de conducir."""
        if use_vision and image:
            return await self._extract_with_vision(image, ocr_text)

        return await self._extract_from_text(ocr_text)

    async def _extract_with_vision(
        self,
        image: bytes,
        ocr_text: str = ""
    ) -> ExtractionResult:
        """Extrae datos usando visión directa del modelo."""
        image_b64 = base64.b64encode(image).decode('utf-8')

        if image[:4] == b'\x89PNG':
            mime_type = "image/png"
        elif image[:2] == b'\xff\xd8':
            mime_type = "image/jpeg"
        else:
            mime_type = "image/png"

        system_content = f"""Eres un experto en permisos de conducir españoles.

IMPORTANTE: Analiza DIRECTAMENTE la imagen del permiso.

El permiso tiene formato tarjeta con campos numerados:

CARA FRONTAL:
- Campo 1: APELLIDOS - Texto en mayúsculas
- Campo 2: NOMBRE - Debajo de apellidos
- Campo 3: FECHA NACIMIENTO - Formato DD.MM.AAAA
- Campo 4a: FECHA EXPEDICIÓN
- Campo 4b: FECHA VALIDEZ
- Campo 4c: AUTORIDAD - "DGT" + ciudad
- Campo 5: NÚMERO PERMISO - Es el DNI/NIE

CARA TRASERA:
- Campo 8: Domicilio
- Campo 9: CATEGORÍAS (AM, A1, A2, A, B, C1, C, D1, D)
- Campo 12: Restricciones (01=gafas)

Convierte fechas DD.MM.AAAA a YYYY-MM-DD.

{self.parser.get_format_instructions()}"""

        ocr_preview = ocr_text[:300] if ocr_text else "No disponible"
        human_content = [
            {
                "type": "text",
                "text": f"""Extrae TODOS los campos del permiso.

Texto OCR de referencia:
{ocr_preview}

Responde SOLO con el JSON estructurado."""
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}
            }
        ]

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=human_content)
        ]

        try:
            response = await self.llm.ainvoke(messages)
            extracted_data = self.parser.parse(response.content)

            return ExtractionResult(
                data=extracted_data.model_dump(),
                confidence=0.85,
                raw_extractions=[{
                    "attempt": 1, "success": True, "method": "direct_vision"
                }]
            )

        except Exception as e:
            return ExtractionResult(
                data={"error": str(e), "method": "vision_failed"},
                confidence=0.0,
                errors=[f"Extracción por visión falló: {str(e)}"],
                raw_extractions=[{
                    "attempt": 1,
                    "success": False,
                    "method": "direct_vision",
                    "error": str(e)
                }]
            )

    async def _extract_from_text(
        self,
        ocr_text: str,
        error: str = None
    ) -> ExtractionResult:
        """Extracción solo con texto OCR"""

        prompt = self.extraction_prompt.format_messages(
            format_instructions=self.parser.get_format_instructions(),
            ocr_text=ocr_text
        )

        response = await self.llm.ainvoke(prompt)

        try:
            extracted_data = self.parser.parse(response.content)
            confidence = self._calculate_confidence(extracted_data, ocr_text)

            if error:
                confidence *= 0.9

            return ExtractionResult(
                data=extracted_data.model_dump(),
                confidence=confidence,
                raw_extractions=[{
                    "attempt": 1, "success": True, "method": "ocr_text"
                }]
            )
        except Exception as e:
            return ExtractionResult(
                data={"error": str(e), "raw_text": ocr_text[:500]},
                confidence=0.0,
                errors=[str(e)],
                raw_extractions=[{
                    "attempt": 1, "success": False, "error": str(e)
                }]
            )

    def get_schema(self) -> type[BaseModel]:
        return DatosPermisoConducir

    def _calculate_confidence(
        self,
        data: DatosPermisoConducir,
        original_text: str
    ) -> float:
        """Calcula confianza de la extracción"""
        score = 1.0
        text_lower = original_text.lower()

        if not data.apellidos:
            score -= 0.15
        if not data.nombre:
            score -= 0.15
        if not data.numero_permiso:
            score -= 0.2
        if not data.fecha_validez:
            score -= 0.15
        if len(data.categorias) == 0:
            score -= 0.15

        if data.numero_permiso:
            num_clean = data.numero_permiso.lower().replace('-', '').replace(' ', '')
            if num_clean not in text_lower.replace(' ', '').replace('-', ''):
                score -= 0.15

        if data.fecha_expedicion and data.fecha_validez:
            if data.fecha_expedicion > data.fecha_validez:
                score -= 0.2

        return max(0.0, score)
