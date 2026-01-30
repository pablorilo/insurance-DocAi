# src/validation/business_rules.py
"""
Reglas de negocio para validación de documentos de seguros.

Sistema basado en reglas declarativas donde cada regla define:
- code: Código único de la regla
- description: Descripción legible
- check: Función lambda que evalúa la regla (True = error detectado)
- enabled: Si la regla está activa
"""

from typing import Any
from datetime import date
from decimal import Decimal

from src.classification.classifier import DocumentType


# =============================================================================
# DEFINICIÓN DE REGLAS POR TIPO DE DOCUMENTO
# =============================================================================

RULES: dict[str, list[dict]] = {
    "DNI": [
        {
            "code": "REGLA_DNI_001",
            "description": "DNI caducado - no válido para tramitaciones",
            "check": lambda d: _is_expired(d.get("fecha_validez")),
            "enabled": True,
        },
        {
            "code": "REGLA_DNI_002",
            "description": "Edad de expedición debe ser >= 14 años",
            "check": lambda d: _check_age_at_date(
                    d.get("fecha_nacimiento"),
                    d.get("fecha_expedicion"), min_age=14
                ),
            "enabled": True,
        },
    ],
    "FACTURA": [
        {
            "code": "REGLA_FACTURA_001",
            "description": "Total debe cuadrar con base imponible + IVA",
            "check": lambda d: _check_factura_total(d),
            "enabled": True,
        },
        {
            "code": "REGLA_FACTURA_002",
            "description": "Tipo de IVA debe ser válido (0%, 4%, 10%, 21%)",
            "check": lambda d: d.get("tipo_iva") not in [0, 4, 10, 21, None],
            "enabled": True,
        },
        {
            "code": "REGLA_FACTURA_003",
            "description": "Fecha de emisión no puede ser futura",
            "check": lambda d: _is_future_date(d.get("fecha_emision")),
            "enabled": True,
        },
        {
            "code": "REGLA_FACTURA_004",
            "description": (
                "Facturas > 4 años pueden no ser válidas fiscalmente"
            ),
            "check": lambda d: _is_older_than_years(d.get("fecha_emision"), 4),
            "enabled": True,
        },
        {
            "code": "REGLA_FACTURA_005",
            "description": "Importes > 50.000€ requieren revisión especial",
            "check": lambda d: _amount_exceeds(d.get("total_factura"), 50000),
            "enabled": True,
        },
    ],
    "PERMISO_CONDUCIR": [
        {
            "code": "REGLA_PERMISO_001",
            "description": "Permiso de conducir caducado",
            "check": lambda d: _is_expired(d.get("fecha_validez")),
            "enabled": True,
        },
        {
            "code": "REGLA_PERMISO_002",
            "description": "Permiso próximo a caducar (< 3 meses)",
            "check": lambda d: _expires_within_days(
                d.get("fecha_validez"), 90
            ),
            "enabled": True,
        },
        {
            "code": "REGLA_PERMISO_003",
            "description": "Fecha de expedición posterior a fecha de validez",
            "check": lambda d: _date_after(
                d.get("fecha_expedicion"), d.get("fecha_validez")
            ),
            "enabled": True,
        },
        {
            "code": "REGLA_PERMISO_004",
            "description": "Debe tener al menos una categoría",
            "check": lambda d: len(d.get("categorias", [])) == 0,
            "enabled": True,
        },
    ],
}


# =============================================================================
# FUNCIONES AUXILIARES PARA LAS REGLAS
# =============================================================================

def _to_date(value) -> date | None:
    """Convierte un valor a date si es posible."""
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _is_expired(fecha_validez) -> bool:
    """Verifica si una fecha de validez ha pasado."""
    fecha = _to_date(fecha_validez)
    return fecha is not None and fecha < date.today()


def _is_future_date(fecha) -> bool:
    """Verifica si una fecha es futura."""
    fecha = _to_date(fecha)
    return fecha is not None and fecha > date.today()


def _is_older_than_years(fecha, years: int) -> bool:
    """Verifica si una fecha es más antigua que X años."""
    fecha = _to_date(fecha)
    if fecha is None:
        return False
    from datetime import timedelta
    return fecha < date.today() - timedelta(days=years * 365)


def _expires_within_days(fecha_validez, days: int) -> bool:
    """Verifica si una fecha caduca dentro de X días
    (pero no está caducada aún).
"""
    fecha = _to_date(fecha_validez)
    if fecha is None:
        return False
    dias_restantes = (fecha - date.today()).days
    return 0 < dias_restantes < days


def _date_after(fecha1, fecha2) -> bool:
    """Verifica si fecha1 es posterior a fecha2."""
    f1 = _to_date(fecha1)
    f2 = _to_date(fecha2)
    if f1 is None or f2 is None:
        return False
    return f1 > f2


def _check_age_at_date(fecha_nacimiento, fecha_ref, min_age: int) -> bool:
    """Verifica si la edad en fecha_ref era menor que min_age."""
    fn = _to_date(fecha_nacimiento)
    fr = _to_date(fecha_ref)
    if fn is None or fr is None:
        return False
    edad = (fr - fn).days // 365
    return edad < min_age


def _amount_exceeds(amount, limit: float) -> bool:
    """Verifica si un importe excede un límite."""
    if amount is None:
        return False
    try:
        return float(amount) > limit
    except (ValueError, TypeError):
        return False


def _check_factura_total(data: dict) -> bool:
    """Verifica que el total de factura cuadre con base + IVA."""
    base = data.get("base_imponible")
    cuota = data.get("cuota_iva")
    total = data.get("total_factura")

    if base is None or cuota is None or total is None:
        return False

    try:
        expected = Decimal(str(base)) + Decimal(str(cuota))
        actual = Decimal(str(total))
        return abs(actual - expected) > Decimal("0.02")
    except (ValueError, TypeError):
        return False


# =============================================================================
# API PÚBLICA
# =============================================================================

def apply_business_rules(
    doc_type: DocumentType, data: dict[str, Any]
) -> list[str]:
    """
    Aplica reglas de negocio específicas según el tipo de documento.

    Args:
        doc_type: Tipo de documento
        data: Diccionario con los datos extraídos

    Returns:
        Lista de errores/advertencias de reglas de negocio
    """
    errors = []

    # Mapear DocumentType a clave en RULES
    type_mapping = {
        DocumentType.DNI: "DNI",
        DocumentType.FACTURA: "FACTURA",
        DocumentType.PERMISO_CONDUCIR: "PERMISO_CONDUCIR",
    }

    rule_key = type_mapping.get(doc_type)
    if not rule_key or rule_key not in RULES:
        return errors

    # Ejecutar cada regla habilitada
    for rule in RULES[rule_key]:
        if rule["enabled"]:
            try:
                if rule["check"](data):
                    errors.append(f"{rule['code']}: {rule['description']}")
            except Exception:
                # Si una regla falla, continuar con las demás
                pass

    return errors


def get_all_rules() -> dict[str, list[dict]]:
    """
    Retorna todas las reglas de negocio con su configuración.
    Útil para documentación, UI de configuración, o endpoints de API.
    """
    return {
        doc_type: [
            {
                "code": r["code"],
                "description": r["description"],
                "enabled": r["enabled"],
            }
            for r in rules
        ]
        for doc_type, rules in RULES.items()
    }


def enable_rule(doc_type: str, rule_code: str, enabled: bool = True) -> bool:
    """
    Activa o desactiva una regla específica.

    Returns:
        True si se encontró y modificó la regla, False si no existe.
    """
    if doc_type not in RULES:
        return False

    for rule in RULES[doc_type]:
        if rule["code"] == rule_code:
            rule["enabled"] = enabled
            return True
    return False
