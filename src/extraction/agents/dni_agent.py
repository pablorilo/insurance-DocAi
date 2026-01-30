# src/extraction/agents/dni_agent.py
from __future__ import annotations
from typing import TYPE_CHECKING, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from datetime import date
import base64

from src.extraction.llm_client import get_llm_client, LLMProvider

if TYPE_CHECKING:
    from src.extraction.agents.base_agent import ExtractionResult


class DatosDNI(BaseModel):
    """Schema para DNI español (Documento Nacional de Identidad)"""

    # Datos personales - Cara frontal
    nombre: str = Field(
        ...,
        description="NOMBRE de pila del titular. Ejemplo: 'MARIA'"
    )
    primer_apellido: str = Field(
        ...,
        description="PRIMER APELLIDO. Ejemplo: 'GARCIA'"
    )
    segundo_apellido: Optional[str] = Field(
        None,
        description="Segundo apellido si existe"
    )

    # Identificación
    numero_dni: str = Field(
        ...,
        description="NUMERO DNI con letra. Formato: 12345678X"
    )
    numero_soporte: Optional[str] = Field(
        None,
        description="Número de soporte del DNI"
    )

    # Fechas
    fecha_nacimiento: date = Field(
        ...,
        description="FECHA NACIMIENTO. Formato: YYYY-MM-DD"
    )
    fecha_expedicion: date = Field(
        ...,
        description="Fecha de expedición del DNI"
    )
    fecha_validez: date = Field(
        ...,
        description="VALIDEZ/CADUCIDAD. Formato: YYYY-MM-DD"
    )

    # Otros datos
    sexo: str = Field(
        ...,
        description="SEXO: 'M' para masculino, 'F' para femenino"
    )
    nacionalidad: str = Field(
        default="ESP",
        description="Nacionalidad, normalmente 'ESP'"
    )
    lugar_nacimiento: Optional[str] = Field(
        None,
        description="Lugar de nacimiento"
    )
    domicilio: Optional[str] = Field(
        None,
        description="Domicilio (cara trasera)"
    )

    # MRZ - Cara trasera
    can_number: Optional[str] = Field(None, description="CAN si es visible")
    mrz_line1: Optional[str] = Field(None, description="Primera línea MRZ")
    mrz_line2: Optional[str] = Field(None, description="Segunda línea MRZ")
    mrz_line3: Optional[str] = Field(None, description="Tercera línea MRZ")


class DNIAgent:
    """Agente especializado en extracción de DNIs."""

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        model: Optional[str] = None
    ):
        self.llm = get_llm_client(
            provider=provider, model=model, temperature=0
        )
        from langchain_core.output_parsers import PydanticOutputParser
        self.parser = PydanticOutputParser(pydantic_object=DatosDNI)

        self.extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """Eres un experto en extracción de datos de DNIs.

Estructura del DNI español:
- Cara frontal: foto, nombre, apellidos, DNI, fecha nacimiento, validez
- Cara trasera: domicilio, lugar nacimiento, MRZ (3 líneas)

Reglas:
1. El DNI tiene 8 números + 1 letra de control
2. Fechas deben estar en formato YYYY-MM-DD
3. Sexo: M (masculino) o F (femenino)
4. Si un campo no está visible, indica null

{format_instructions}
"""),
            ("human", """Extrae los datos del siguiente DNI:

{ocr_text}

Responde SOLO con el JSON estructurado.""")
        ])

    async def extract(
        self,
        ocr_text: str,
        image: bytes = None,
        use_vision: bool = False
    ) -> "ExtractionResult":
        """Extrae datos del DNI."""
        from src.extraction.agents.base_agent import ExtractionResult

        if use_vision and image:
            return await self._extract_with_vision(image, ocr_text)

        prompt = self.extraction_prompt.format_messages(
            format_instructions=self.parser.get_format_instructions(),
            ocr_text=ocr_text
        )

        response = await self.llm.ainvoke(prompt)

        try:
            extracted_data = self.parser.parse(response.content)
            confidence = self._calculate_confidence(extracted_data, ocr_text)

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

    async def _extract_with_vision(
        self,
        image: bytes,
        ocr_text: str = ""
    ) -> "ExtractionResult":
        """Extrae datos del DNI usando visión directa del modelo."""
        from src.extraction.agents.base_agent import ExtractionResult

        image_b64 = base64.b64encode(image).decode('utf-8')

        if image[:4] == b'\x89PNG':
            mime_type = "image/png"
        elif image[:2] == b'\xff\xd8':
            mime_type = "image/jpeg"
        else:
            mime_type = "image/png"

        system_content = f"""Eres un experto en extracción de datos de DNIs.

IMPORTANTE: Analiza DIRECTAMENTE la imagen del DNI.

ESTRUCTURA DEL DNI ESPAÑOL:

CARA FRONTAL:
- APELLIDOS: En mayúsculas, parte superior derecha
- NOMBRE: Debajo de apellidos
- NÚMERO DNI: En grande, 8 dígitos + 1 letra
- FECHA NACIMIENTO: Formato DD MM YYYY
- SEXO: "M" o "F"
- VALIDEZ: Fecha hasta la que es válido

CARA TRASERA:
- DOMICILIO: Dirección completa
- LUGAR NACIMIENTO: Ciudad/provincia
- MRZ: 3 líneas de caracteres

Convierte fechas a formato YYYY-MM-DD.

{self.parser.get_format_instructions()}"""

        ocr_preview = ocr_text[:300] if ocr_text else "No disponible"
        human_content = [
            {
                "type": "text",
                "text": f"""Extrae TODOS los campos del DNI.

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

    def _calculate_confidence(
        self,
        data: DatosDNI,
        original_text: str
    ) -> float:
        """Calcula confianza de la extracción"""
        score = 1.0
        text_lower = original_text.lower()

        if not data.numero_dni:
            score -= 0.2
        if not data.nombre:
            score -= 0.15
        if not data.primer_apellido:
            score -= 0.15
        if not data.fecha_nacimiento:
            score -= 0.1

        if data.numero_dni:
            dni_clean = data.numero_dni.lower().replace('-', '').replace(' ', '')
            if dni_clean not in text_lower.replace(' ', '').replace('-', ''):
                score -= 0.15

        return max(0.0, score)
