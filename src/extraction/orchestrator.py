# src/extraction/orchestrator.py
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Literal
import operator

from src.classification.classifier import DocumentType
from src.extraction.agents import (
    FacturaAgent,
    DNIAgent,
    PermisoAgent
)


class ExtractionState(TypedDict):
    # Inputs
    document_image: bytes
    ocr_text: str
    document_type: DocumentType
    ocr_confidence: float  # Confianza del OCR (0.0 - 1.0)

    # Processing
    messages: Annotated[list, operator.add]
    extracted_data: dict
    validation_errors: list[str]
    use_vision: bool  # Si True, usar visión directa en lugar de OCR

    # Output
    final_result: dict | None
    confidence_score: float
    needs_human_review: bool


class DocumentExtractionOrchestrator:
    """
    Orquestador que dirige el documento al agente especializado
    y coordina la extracción y validación.
    """

    def __init__(self):
        self.agents = {
            DocumentType.FACTURA: FacturaAgent(),
            DocumentType.DNI: DNIAgent(),
            DocumentType.PERMISO_CONDUCIR: PermisoAgent(),
        }
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(ExtractionState)

        # Nodos
        workflow.add_node("check_ocr_quality", self.check_ocr_quality)
        workflow.add_node("router", self.route_to_agent)
        workflow.add_node("extract", self.extract_data)
        workflow.add_node("validate", self.validate_extraction)
        workflow.add_node("enrich", self.enrich_data)
        workflow.add_node("human_review_check", self.check_human_review)

        # Edges
        workflow.set_entry_point("check_ocr_quality")
        workflow.add_edge("check_ocr_quality", "router")
        workflow.add_edge("router", "extract")
        workflow.add_edge("extract", "validate")
        workflow.add_edge("validate", "enrich")
        workflow.add_edge("enrich", "human_review_check")
        workflow.add_edge("human_review_check", END)

        return workflow.compile()

    async def check_ocr_quality(self, state: ExtractionState) -> ExtractionState:
        """
        Evalúa la calidad del OCR y decide el método de extracción.
        Si confianza < 70%, usa visión directa del modelo.
        """
        OCR_THRESHOLD = 0.70
        ocr_conf = state.get("ocr_confidence", 1.0)
        use_vision = ocr_conf < OCR_THRESHOLD

        state["use_vision"] = use_vision
        state["messages"].append({
            "role": "system",
            "content": f"OCR confidence: {ocr_conf:.0%} → {'VISION DIRECTA' if use_vision else 'texto OCR'}"
        })

        return state

    async def route_to_agent(self, state: ExtractionState) -> ExtractionState:
        """Selecciona el agente apropiado basado en tipo de documento"""
        doc_type = state["document_type"]
        agent = self.agents.get(doc_type)

        if not agent:
            state["validation_errors"].append(f"No agent for type: {doc_type}")
            state["needs_human_review"] = True

        state["messages"].append({
            "role": "system",
            "content": f"Routed to {doc_type.value} agent"
        })

        return state

    async def extract_data(self, state: ExtractionState) -> ExtractionState:
        """
        Ejecuta la extracción con el agente especializado.

        Si use_vision=True (OCR confidence < 70%), pasa la imagen directamente
        al modelo para que la analice visualmente.
        """
        doc_type = state["document_type"]
        agent = self.agents.get(doc_type)

        if agent:
            use_vision = state.get("use_vision", False)

            # Log del método usado
            method = "vision_directa" if use_vision else "texto_ocr"
            state["messages"].append({
                "role": "system",
                "content": (
                    f"Extraction method: {method} (OCR confidence:"
                    f" {state.get('ocr_confidence', 0):.0%})")
            })

            extracted = await agent.extract(
                ocr_text=state["ocr_text"],
                image=state["document_image"],
                use_vision=use_vision
            )
            state["extracted_data"] = extracted.data
            state["confidence_score"] = extracted.confidence

        return state

    async def validate_extraction(
        self, state: ExtractionState
    ) -> ExtractionState:
        """Valida los datos extraídos"""
        from src.validation.schema_validator import validate_document
        from src.validation.business_rules import apply_business_rules

        # Validación de schema
        schema_errors = validate_document(
            state["document_type"],
            state["extracted_data"]
        )

        # Reglas de negocio
        business_errors = apply_business_rules(
            state["document_type"],
            state["extracted_data"]
        )

        state["validation_errors"] = schema_errors + business_errors

        return state

    def validation_router(self, state: ExtractionState) -> Literal["valid", "invalid", "failed"]:
        """Decide siguiente paso basado en validación"""
        errors = state["validation_errors"]
        retries = len([m for m in state["messages"] if "retry" in str(m)])

        if not errors:
            return "valid"
        elif retries < 1:  # Solo 1 reintento máximo para evitar bucles
            state["messages"].append(
                {"role": "system", "content": f"retry_{retries + 1}"}
            )
            return "invalid"
        else:
            return "failed"

    async def enrich_data(self, state: ExtractionState) -> ExtractionState:
        """Enriquece los datos extraídos"""
        # Normalización de fechas
        # Validación de NIFs
        # Geocoding de direcciones
        # etc.
        return state

    async def check_human_review(
        self, state: ExtractionState
    ) -> ExtractionState:
        """Determina si necesita revisión humana"""
        state["needs_human_review"] = (
            state["confidence_score"] < 0.8 or
            len(state["validation_errors"]) > 0
        )

        state["final_result"] = {
            "data": state["extracted_data"],
            "confidence": state["confidence_score"],
            "errors": state["validation_errors"],
            "needs_review": state["needs_human_review"]
        }

        return state

    async def process_document(
        self,
        image: bytes,
        ocr_text: str,
        doc_type: DocumentType,
        ocr_confidence: float = 1.0
    ) -> dict:
        """
        Procesa un documento completo.

        Args:
            image: Imagen del documento en bytes
            ocr_text: Texto extraído por OCR
            doc_type: Tipo de documento clasificado
            ocr_confidence: Confianza del OCR (0.0 - 1.0)
                           Si < 0.7, se usa visión directa en lugar de OCR

        Returns:
            dict con datos extraídos, confianza, errores y flag de revisión
        """
        initial_state: ExtractionState = {
            "document_image": image,
            "ocr_text": ocr_text,
            "document_type": doc_type,
            "ocr_confidence": ocr_confidence,
            "messages": [],
            "extracted_data": {},
            "validation_errors": [],
            "use_vision": False,  # Se determina en check_ocr_quality
            "final_result": None,
            "confidence_score": 0.0,
            "needs_human_review": False
        }

        final_state = await self.graph.ainvoke(initial_state)

        # Añadir info del método usado al resultado
        result = final_state["final_result"]
        if result:
            result["extraction_method"] = (
                "direct_vision" if final_state["use_vision"] else "ocr_text"
            )
            result["ocr_confidence"] = ocr_confidence

        return result
