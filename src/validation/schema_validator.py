# src/validation/schema_validator.py
"""
Validador de esquemas para los datos extraídos de documentos.
"""

from typing import Any
from pydantic import ValidationError

from src.classification.classifier import DocumentType
from src.extraction.agents.dni_agent import DatosDNI
from src.extraction.agents.factura_agent import DatosFactura
from src.extraction.agents.permiso_conducir_agent import DatosPermisoConducir


# Mapeo de tipos de documento a schemas
DOCUMENT_SCHEMAS = {
    DocumentType.DNI: DatosDNI,
    DocumentType.FACTURA: DatosFactura,
    DocumentType.PERMISO_CONDUCIR: DatosPermisoConducir,
}

# Campos requeridos por tipo de documento
REQUIRED_FIELDS = {
    DocumentType.DNI: [
        "nombre", "primer_apellido", "numero_dni",
        "fecha_nacimiento", "fecha_validez"
    ],
    DocumentType.FACTURA: [
        "emisor_nombre", "emisor_nif", "receptor_nombre", "receptor_nif",
        "numero_factura", "fecha_emision", "total_factura"
    ],
    DocumentType.PERMISO_CONDUCIR: [
        "nombre", "apellidos", "numero_permiso",
        "fecha_expedicion", "fecha_validez"
    ],
}


def validate_document(doc_type: DocumentType, data: dict[str, Any]) -> list[str]:
    """
    Valida los datos extraídos contra el schema correspondiente.

    Args:
        doc_type: Tipo de documento
        data: Diccionario con los datos extraídos

    Returns:
        Lista de errores de validación (vacía si todo OK)
    """
    errors = []

    # Obtener schema correspondiente
    schema = DOCUMENT_SCHEMAS.get(doc_type)
    if not schema:
        errors.append(f"No hay schema definido para: {doc_type.value}")
        return errors

    # Validar campos requeridos
    required = REQUIRED_FIELDS.get(doc_type, [])
    missing_fields = [f for f in required if not data.get(f)]
    if missing_fields:
        errors.append(f"Campos requeridos faltantes: {', '.join(missing_fields)}")

    # Validar contra schema Pydantic
    try:
        schema(**data)
    except ValidationError as e:
        for error in e.errors():
            field = ".".join(str(loc) for loc in error["loc"])
            msg = error["msg"]
            errors.append(f"Error en campo '{field}': {msg}")
    except Exception as e:
        errors.append(f"Error de validación inesperado: {str(e)}")

    return errors
