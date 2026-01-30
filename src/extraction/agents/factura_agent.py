# src/extraction/agents/factura_agent.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from typing import Optional
from datetime import date
from decimal import Decimal
import base64

from src.extraction.llm_client import get_llm_client, LLMProvider


class LineaFactura(BaseModel):
    """Línea de detalle de la factura"""
    descripcion: str = Field(..., description="Descripción del producto")
    cantidad: float = Field(..., ge=0, description="Cantidad de unidades")
    precio_unitario: Decimal = Field(..., ge=0, description="Precio unitario")
    importe: Decimal = Field(..., ge=0, description="Importe de la línea")


class DatosFactura(BaseModel):
    """Schema para facturas españolas"""

    # Datos del EMISOR
    emisor_nombre: str = Field(
        ...,
        description="NOMBRE/RAZON SOCIAL del emisor"
    )
    emisor_nif: str = Field(
        ...,
        description="NIF o CIF del emisor"
    )
    emisor_direccion: Optional[str] = Field(
        None,
        description="Dirección del emisor"
    )

    # Datos del RECEPTOR
    receptor_nombre: str = Field(
        ...,
        description="NOMBRE del cliente/receptor"
    )
    receptor_nif: str = Field(
        ...,
        description="NIF del cliente/receptor"
    )
    receptor_direccion: Optional[str] = Field(
        None,
        description="Dirección del cliente"
    )

    # Datos de la FACTURA
    numero_factura: str = Field(
        ...,
        description="NUMERO DE FACTURA"
    )
    fecha_emision: date = Field(
        ...,
        description="FECHA de la factura (YYYY-MM-DD)"
    )
    fecha_vencimiento: Optional[date] = Field(
        None,
        description="Fecha de vencimiento"
    )

    # IMPORTES
    base_imponible: Decimal = Field(
        ...,
        ge=0,
        description="BASE IMPONIBLE"
    )
    tipo_iva: float = Field(
        ...,
        ge=0, le=100,
        description="TIPO DE IVA en porcentaje"
    )
    cuota_iva: Decimal = Field(
        ...,
        ge=0,
        description="CUOTA IVA en euros"
    )
    total_factura: Decimal = Field(
        ...,
        ge=0,
        description="TOTAL FACTURA"
    )

    # Líneas de detalle (opcional)
    lineas: list[LineaFactura] = Field(
        default_factory=list,
        description="Líneas de detalle"
    )

    # Metadata
    moneda: str = Field(default="EUR")
    forma_pago: Optional[str] = Field(None, description="Forma de pago")


class ExtractionResult(BaseModel):
    data: dict
    confidence: float
    raw_extractions: list[dict] = []
    errors: list[str] = []


class FacturaAgent:
    """Agente especializado en extracción de facturas."""

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        model: Optional[str] = None
    ):
        self.llm = get_llm_client(
            provider=provider, model=model, temperature=0
        )
        self.parser = PydanticOutputParser(pydantic_object=DatosFactura)

        self.extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """Eres un experto en extracción de facturas españolas.

Reglas importantes:
1. NIFs: 8 números + letra o letra + 7 números + letra
2. Fechas: formato YYYY-MM-DD
3. Importes: números decimales
4. Si un campo no está presente: null
5. Verificar: base_imponible + cuota_iva = total_factura

{format_instructions}
"""),
            ("human", """Extrae los datos de la siguiente factura:

{ocr_text}

Responde SOLO con el JSON estructurado.""")
        ])

    async def extract(
        self,
        ocr_text: str,
        image: bytes = None,
        use_vision: bool = False
    ) -> ExtractionResult:
        """Extrae datos de una factura."""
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
            return await self._extract_with_correction(ocr_text, str(e))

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

        system_content = f"""Eres un experto en extracción de facturas españolas.

IMPORTANTE: Analiza DIRECTAMENTE la imagen del documento.

Reglas:
1. NIFs: 8 números + letra o letra + 7 números + letra
2. Fechas: formato YYYY-MM-DD
3. Importes: números decimales
4. Si no es visible: null
5. Verificar: base_imponible + cuota_iva = total_factura

{self.parser.get_format_instructions()}"""

        ocr_preview = ocr_text[:500] if ocr_text else "No disponible"
        human_content = [
            {
                "type": "text",
                "text": f"""Analiza esta factura y extrae todos los datos.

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
            confidence = self._calculate_confidence_vision(extracted_data)

            return ExtractionResult(
                data=extracted_data.model_dump(),
                confidence=confidence,
                raw_extractions=[{
                    "attempt": 1, "success": True, "method": "direct_vision"
                }]
            )

        except Exception as e:
            return ExtractionResult(
                data={"error": str(e), "method": "vision_failed"},
                confidence=0.0,
                raw_extractions=[{
                    "attempt": 1,
                    "success": False,
                    "method": "direct_vision",
                    "error": str(e)
                }],
                errors=[f"Extracción por visión falló: {str(e)}"]
            )

    def _calculate_confidence_vision(self, data: DatosFactura) -> float:
        """Calcula confianza para extracción por visión"""
        score = 0.9

        required_fields = [
            'emisor_nombre', 'emisor_nif', 'numero_factura',
            'fecha_emision', 'total_factura'
        ]

        for field in required_fields:
            if getattr(data, field, None) is None:
                score -= 0.1

        if data.base_imponible and data.cuota_iva and data.total_factura:
            expected_total = data.base_imponible + data.cuota_iva
            if abs(data.total_factura - expected_total) > Decimal('0.01'):
                score -= 0.15

        return max(0.0, min(score, 0.95))

    async def _extract_with_correction(
        self,
        ocr_text: str,
        error: str
    ) -> ExtractionResult:
        """Re-intenta extracción corrigiendo errores"""

        correction_prompt = ChatPromptTemplate.from_messages([
            ("system", """Eres un experto corrigiendo extracciones de facturas.

La extracción anterior falló con este error:
{error}

Corrige los datos y asegúrate de que:
1. Los NIFs sean válidos
2. Los números cuadren matemáticamente
3. Las fechas tengan formato correcto

{format_instructions}
"""),
            ("human", """Documento original:

{ocr_text}

Proporciona una extracción corregida.""")
        ])

        prompt = correction_prompt.format_messages(
            error=error,
            format_instructions=self.parser.get_format_instructions(),
            ocr_text=ocr_text
        )

        response = await self.llm.ainvoke(prompt)

        try:
            extracted_data = self.parser.parse(response.content)
            return ExtractionResult(
                data=extracted_data.model_dump(),
                confidence=0.7,
                raw_extractions=[
                    {"attempt": 1, "success": False, "error": error},
                    {"attempt": 2, "success": True}
                ]
            )
        except Exception as e:
            return ExtractionResult(
                data={"error": str(e), "raw_text": ocr_text[:500]},
                confidence=0.0,
                raw_extractions=[
                    {"attempt": 1, "success": False},
                    {"attempt": 2, "success": False, "error": str(e)}
                ],
                errors=[str(e)]
            )

    def _calculate_confidence(
        self,
        data: DatosFactura,
        original_text: str
    ) -> float:
        """Calcula confianza basada en completitud y coherencia"""
        score = 1.0

        required_fields = [
            'emisor_nombre', 'emisor_nif', 'receptor_nombre',
            'receptor_nif', 'numero_factura', 'fecha_emision', 'total_factura'
        ]

        for field in required_fields:
            if getattr(data, field, None) is None:
                score -= 0.1

        text_lower = original_text.lower()

        if data.emisor_nif and data.emisor_nif.lower() not in text_lower:
            score -= 0.15

        if data.numero_factura and data.numero_factura.lower() not in text_lower:
            score -= 0.1

        expected_total = data.base_imponible + data.cuota_iva
        if abs(data.total_factura - expected_total) > Decimal('0.01'):
            score -= 0.2

        return max(0.0, score)
