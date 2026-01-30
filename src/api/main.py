# src/api/main.py
"""
API REST para procesamiento de documentos de seguros.
"""
import os
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session
import uuid
from datetime import datetime
import time

from src.pipeline import DocumentPipeline
from src.database.connection import get_db_dependency, init_db
from src.database.repository import DocumentRepository

# Configuración
USE_DATABASE = bool(os.getenv("DATABASE_URL"))

app = FastAPI(
    title="InsuranceDoc AI",
    description="Sistema de procesamiento de documentos de seguros",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    """Inicializa la base de datos al arrancar."""
    if USE_DATABASE:
        try:
            init_db()
            print("✓ Base de datos inicializada")
        except Exception as e:
            print(f"⚠ Error conectando a BD: {e}")


# Pipeline unificado
pipeline = DocumentPipeline()

# Almacenamiento en memoria (fallback si no hay BD)
tasks_memory: dict[str, dict] = {}


class TaskStatus(BaseModel):
    task_id: str
    status: str
    progress: int = 0
    result: Optional[dict] = None


@app.post("/api/v1/documents/process", response_model=TaskStatus)
async def process_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db_dependency),
):
    """
    Procesa un documento de forma asíncrona.

    Soporta: PDF, PNG, JPG, TIFF

    Tipos detectados automáticamente:
    - factura
    - dni
    - permiso_conducir
    """
    allowed = ["application/pdf", "image/png", "image/jpeg", "image/tiff"]
    if file.content_type not in allowed:
        raise HTTPException(400, f"Tipo no soportado: {file.content_type}")

    task_id = str(uuid.uuid4())
    content = await file.read()
    filename = file.filename or "document"

    # Crear registro
    if USE_DATABASE:
        repo = DocumentRepository(db)
        repo.create(task_id, filename, file.content_type)
    else:
        tasks_memory[task_id] = {"status": "pending", "progress": 0}

    # Procesar en background
    background_tasks.add_task(
        _process_task,
        task_id=task_id,
        content=content,
        content_type=file.content_type,
        filename=filename
    )

    return TaskStatus(task_id=task_id, status="pending", progress=0)


async def _process_task(
    task_id: str,
    content: bytes,
    content_type: str,
    filename: str
):
    """Tarea de procesamiento usando el pipeline unificado."""
    start_time = time.time()

    try:
        # Actualizar estado
        if USE_DATABASE:
            from src.database.connection import get_db
            with get_db() as db:
                repo = DocumentRepository(db)
                repo.update_status(task_id, "processing", 10)
        else:
            tasks_memory[task_id]["status"] = "processing"
            tasks_memory[task_id]["progress"] = 10

        # Procesar documento
        result = await pipeline.process_bytes(content, content_type, filename)
        processing_time = (time.time() - start_time) * 1000

        # Guardar resultado
        if USE_DATABASE:
            with get_db() as db:
                repo = DocumentRepository(db)
                repo.save_result(task_id, result, processing_time)
        else:
            tasks_memory[task_id] = {
                "status": "completed",
                "progress": 100,
                "result": {
                    "task_id": task_id,
                    "filename": result.filename,
                    "document_type": result.document_type.value,
                    "extracted_data": result.extracted_data,
                    "confidence": {
                        "ocr": result.ocr_confidence,
                        "classification": result.classification_confidence,
                        "extraction": result.extraction_confidence,
                    },
                    "extraction_method": result.extraction_method,
                    "needs_review": result.needs_review,
                    "errors": result.errors,
                    "processing_time_ms": processing_time
                }
            }

    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        if USE_DATABASE:
            from src.database.connection import get_db
            with get_db() as db:
                repo = DocumentRepository(db)
                repo.save_error(task_id, str(e), processing_time)
        else:
            tasks_memory[task_id] = {
                "status": "failed",
                "result": {"task_id": task_id, "error": str(e)}
            }


@app.get("/api/v1/documents/{task_id}/status", response_model=TaskStatus)
async def get_status(task_id: str, db: Session = Depends(get_db_dependency)):
    """Obtiene el estado de una tarea de procesamiento."""
    if USE_DATABASE:
        repo = DocumentRepository(db)
        doc = repo.get(task_id)
        if not doc:
            raise HTTPException(404, "Task not found")
        return TaskStatus(
            task_id=task_id,
            status=doc.status,
            progress=int(doc.progress or 0),
            result=doc.to_dict() if doc.status == "completed" else None
        )
    else:
        if task_id not in tasks_memory:
            raise HTTPException(404, "Task not found")
        task = tasks_memory[task_id]
        return TaskStatus(
            task_id=task_id,
            status=task["status"],
            progress=task.get("progress", 0),
            result=task.get("result")
        )


@app.get("/api/v1/documents")
async def list_documents(
    limit: int = 50,
    status: Optional[str] = None,
    db: Session = Depends(get_db_dependency)
):
    """Lista los documentos procesados."""
    if not USE_DATABASE:
        return {"documents": list(tasks_memory.values())[:limit]}

    repo = DocumentRepository(db)
    if status:
        docs = repo.list_by_status(status, limit)
    else:
        docs = repo.list_recent(limit)

    return {"documents": [d.to_dict() for d in docs]}


@app.post("/api/v1/documents/process/sync")
async def process_document_sync(file: UploadFile = File(...)):
    """
    Procesa un documento de forma síncrona (espera el resultado).
    Útil para documentos pequeños o testing.
    """
    allowed = ["application/pdf", "image/png", "image/jpeg", "image/tiff"]
    if file.content_type not in allowed:
        raise HTTPException(400, f"Tipo no soportado: {file.content_type}")

    content = await file.read()
    result = await pipeline.process_bytes(
        content,
        file.content_type,
        file.filename or "document"
    )

    return result.to_dict()


@app.get("/api/v1/health")
async def health():
    """Health check del servicio."""
    health_status = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "database": "disabled"
    }

    if USE_DATABASE:
        try:
            from src.database.connection import engine
            with engine.connect() as conn:
                conn.execute("SELECT 1")
            health_status["database"] = "connected"
        except Exception as e:
            health_status["database"] = f"error: {str(e)[:50]}"

    return health_status
