#!/usr/bin/env python3
"""
Demo de InsuranceDoc AI - Prueba end-to-end del sistema completo.

Uso:
    python scripts/demo.py                    # Procesa docs en data/raw
    python scripts/demo.py archivo.pdf        # Procesa un archivo específico
    python scripts/demo.py --no-extraction    # Solo OCR y clasificación
    python scripts/demo.py --save-db          # Guarda resultados en PostgreSQL

Consultas a base de datos:
    python scripts/demo.py --list             # Lista documentos guardados
    python scripts/demo.py --list 10          # Lista últimos 10 documentos
    python scripts/demo.py --get <id>         # Ver documento por ID
    python scripts/demo.py --stats            # Estadísticas de la BD
"""

import asyncio
import sys
import os
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import DocumentPipeline, ProcessingResult

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def get_db_available() -> tuple[bool, str]:
    """Verifica si la BD está disponible. Retorna (disponible, mensaje)."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        return False, "DATABASE_URL no configurada"
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(db_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        # Crear tablas si no existen
        from src.database.connection import init_db
        init_db()
        return True, "Conectada"
    except Exception as e:
        return False, str(e)[:80]


def print_result(result: ProcessingResult, show_extraction: bool = True):
    """Muestra el resultado de forma legible."""
    print(f"\n📄 {result.filename} ({result.file_size / 1024:.1f} KB)")
    print(f"   OCR: {len(result.ocr_text)} chars, {result.ocr_confidence:.0%} confianza")
    print(f"   Tipo: {result.document_type.value} ({result.classification_confidence:.0%})")

    if show_extraction and result.extracted_data:
        method = "visión" if result.extraction_method == "direct_vision" else "OCR"
        print(f"   Extracción ({method}): {result.extraction_confidence:.0%} confianza")

        for key, value in list(result.extracted_data.items())[:8]:
            if value is not None and key != "error":
                print(f"      • {key}: {str(value)[:50]}")

    system_errors = [e for e in result.errors if "API key" in e or "timeout" in e.lower()]
    validation_errors = [e for e in result.errors if e.startswith("REGLA_")]
    other_errors = [
        e for e in result.errors
        if e not in system_errors and e not in validation_errors
    ]

    if system_errors:
        print(f"   ❌ Error: {system_errors[0][:60]}")
    if other_errors:
        print(f"   ⚠️  {len(other_errors)} errores: {other_errors[0][:60]}...")
    if validation_errors:
        print(f"   📋 {len(validation_errors)} avisos de validación:")
        for err in validation_errors[:3]:
            print(f"      - {err}")

    if result.needs_review:
        print("   🔍 Requiere revisión manual")


def save_to_db(result: ProcessingResult, processing_time_ms: float) -> str:
    """Guarda el resultado en la base de datos. Retorna el ID."""
    from src.database.connection import get_db
    from src.database.repository import DocumentRepository

    task_id = str(uuid.uuid4())

    with get_db() as db:
        repo = DocumentRepository(db)
        repo.create(task_id, result.filename)
        repo.save_result(task_id, result, processing_time_ms)

    return task_id


def cmd_list(limit: int = 20):
    """Lista documentos de la base de datos."""
    from src.database.connection import get_db
    from src.database.repository import DocumentRepository

    print("\n" + "=" * 70)
    print("  DOCUMENTOS EN BASE DE DATOS")
    print("=" * 70)

    with get_db() as db:
        repo = DocumentRepository(db)
        docs = repo.list_recent(limit)

        if not docs:
            print("\n  (No hay documentos guardados)")
            return

        print(f"\n  {'ID':<36} {'Archivo':<20} {'Tipo':<15} {'Estado'}")
        print("  " + "-" * 66)

        for doc in docs:
            doc_type = doc.document_type or "?"
            print(f"  {doc.id:<36} {doc.filename[:20]:<20} {doc_type:<15} {doc.status}")

    print(f"\n  Total: {len(docs)} documentos")
    print("=" * 70 + "\n")


def cmd_get(doc_id: str):
    """Muestra detalle de un documento."""
    from src.database.connection import get_db
    from src.database.repository import DocumentRepository

    with get_db() as db:
        repo = DocumentRepository(db)
        doc = repo.get(doc_id)

        if not doc:
            print(f"\n  ❌ Documento no encontrado: {doc_id}\n")
            return

        print("\n" + "=" * 60)
        print(f"  DOCUMENTO: {doc.id}")
        print("=" * 60)

        print(f"\n  Archivo: {doc.filename}")
        print(f"  Estado: {doc.status}")
        print(f"  Tipo: {doc.document_type}")
        print(f"  Creado: {doc.created_at}")
        print(f"  Completado: {doc.completed_at}")
        print(f"  Tiempo: {doc.processing_time_ms:.0f}ms" if doc.processing_time_ms else "")

        print(f"\n  Confianza OCR: {doc.ocr_confidence:.0%}" if doc.ocr_confidence else "")
        print(f"  Confianza clasificación: {doc.classification_confidence:.0%}" if doc.classification_confidence else "")
        print(f"  Confianza extracción: {doc.extraction_confidence:.0%}" if doc.extraction_confidence else "")
        print(f"  Método: {doc.extraction_method}")
        print(f"  Revisión manual: {'Sí' if doc.needs_review else 'No'}")

        if doc.extracted_data:
            print("\n  Datos extraídos:")
            for key, value in doc.extracted_data.items():
                if value is not None:
                    print(f"    • {key}: {str(value)[:50]}")

        if doc.validation_errors:
            print("\n  Errores de validación:")
            for err in doc.validation_errors:
                print(f"    - {err}")

        if doc.error_message:
            print(f"\n  ❌ Error: {doc.error_message}")

        print("=" * 60 + "\n")


def cmd_stats():
    """Muestra estadísticas de la base de datos."""
    from src.database.connection import get_db
    from src.database.models import DocumentResult
    from sqlalchemy import func

    print("\n" + "=" * 50)
    print("  ESTADÍSTICAS DE BASE DE DATOS")
    print("=" * 50)

    with get_db() as db:
        total = db.query(func.count(DocumentResult.id)).scalar()
        completed = db.query(func.count(DocumentResult.id)).filter(
            DocumentResult.status == "completed"
        ).scalar()
        failed = db.query(func.count(DocumentResult.id)).filter(
            DocumentResult.status == "failed"
        ).scalar()

        # Por tipo de documento
        by_type = db.query(
            DocumentResult.document_type,
            func.count(DocumentResult.id)
        ).group_by(DocumentResult.document_type).all()

        # Tiempo promedio
        avg_time = db.query(func.avg(DocumentResult.processing_time_ms)).filter(
            DocumentResult.processing_time_ms.isnot(None)
        ).scalar()

    print(f"\n  Total documentos: {total}")
    print(f"  ✅ Completados: {completed}")
    print(f"  ❌ Fallidos: {failed}")
    print(f"  ⏱️  Tiempo promedio: {avg_time:.0f}ms" if avg_time else "")

    if by_type:
        print("\n  Por tipo:")
        for doc_type, count in by_type:
            print(f"    • {doc_type or 'sin clasificar'}: {count}")

    print("=" * 50 + "\n")


async def main():
    args = sys.argv[1:]

    # Comandos de BD
    if "--list" in args:
        available, msg = get_db_available()
        if not available:
            print(f"\n  ❌ Base de datos no disponible: {msg}\n")
            return
        idx = args.index("--list")
        limit = int(args[idx + 1]) if idx + 1 < len(args) and args[idx + 1].isdigit() else 20
        cmd_list(limit)
        return

    if "--get" in args:
        available, msg = get_db_available()
        if not available:
            print(f"\n  ❌ Base de datos no disponible: {msg}\n")
            return
        idx = args.index("--get")
        if idx + 1 >= len(args):
            print("\n  ❌ Falta ID del documento: --get <id>\n")
            return
        cmd_get(args[idx + 1])
        return

    if "--stats" in args:
        available, msg = get_db_available()
        if not available:
            print(f"\n  ❌ Base de datos no disponible: {msg}\n")
            return
        cmd_stats()
        return

    # Procesamiento normal
    print("\n" + "=" * 60)
    print("  INSURANCE DOC AI - Demo End-to-End")
    print("=" * 60)

    skip_extraction = "--no-extraction" in args
    save_db = "--save-db" in args
    files = [a for a in args if not a.startswith("--")]

    # Estado
    has_key = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))
    db_available, db_msg = get_db_available()

    print(f"\n  API Key: {'✓ Configurada' if has_key else '✗ No configurada'}")
    print(f"  Base de datos: {'✓ ' + db_msg if db_available else '✗ ' + db_msg}")

    if save_db and not db_available:
        print("  ⚠️  --save-db ignorado")
        save_db = False

    pipeline = DocumentPipeline()

    # Archivos a procesar
    if files:
        paths = [Path(f) for f in files if Path(f).exists()]
    else:
        extensions = {".pdf", ".png", ".jpg", ".jpeg", ".tiff"}
        paths = sorted([
            f for f in DATA_DIR.iterdir()
            if f.suffix.lower() in extensions
        ]) if DATA_DIR.exists() else []

    if not paths:
        print(f"\n  ⚠️  No hay documentos. Añade archivos a {DATA_DIR}")
        return

    print(f"  Documentos: {len(paths)}")
    if save_db:
        print("  💾 Guardando en base de datos")

    # Procesar
    results = []
    saved_ids = []

    for path in paths:
        start = time.time()
        result = await pipeline.process_file(path)
        elapsed = (time.time() - start) * 1000

        print_result(result, show_extraction=not skip_extraction)

        if save_db:
            doc_id = save_to_db(result, elapsed)
            saved_ids.append(doc_id)
            print(f"   💾 Guardado: {doc_id[:8]}...")

        results.append(result)

    # Resumen
    print("\n" + "=" * 60)
    print("  RESUMEN")
    print("-" * 60)

    procesados = sum(1 for r in results if r.success and r.extracted_data)
    sin_api = sum(1 for r in results if any("API key" in e for e in r.errors))
    con_validacion = sum(1 for r in results if any(e.startswith("REGLA_") for e in r.errors))

    print(f"  📊 Total documentos: {len(results)}")
    print(f"  ✅ Procesados correctamente: {procesados}")
    if sin_api:
        print(f"  ⏸️  Sin API key (no extraídos): {sin_api}")
    if con_validacion:
        print(f"  📋 Con avisos de validación: {con_validacion}")
    if saved_ids:
        print(f"  💾 Guardados en BD: {len(saved_ids)}")

    # Resumen desde BD
    if save_db and saved_ids:
        print("\n" + "-" * 60)
        print("  VERIFICACIÓN EN BASE DE DATOS")
        print("-" * 60)

        from src.database.connection import get_db
        from src.database.repository import DocumentRepository

        with get_db() as db:
            repo = DocumentRepository(db)
            print(f"\n  {'ID':<10} {'Archivo':<25} {'Tipo':<12} {'Confianza'}")
            print("  " + "-" * 56)

            for doc_id in saved_ids:
                doc = repo.get(doc_id)
                if doc:
                    conf = f"{doc.extraction_confidence:.0%}" if doc.extraction_confidence else "-"
                    print(f"  {doc_id[:8]:<10} {doc.filename[:25]:<25} {doc.document_type or '?':<12} {conf}")

            # Total en BD
            from src.database.models import DocumentResult
            from sqlalchemy import func
            total_bd = db.query(func.count(DocumentResult.id)).scalar()
            print(f"\n  📁 Total documentos en BD: {total_bd}")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
