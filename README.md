# InsuranceDoc AI

Sistema inteligente de procesamiento de documentos para el sector seguros.

## Características

- **OCR con Tesseract**: Extracción de texto con detección de confianza
- **Clasificación automática**: Detecta el tipo de documento por patrones de texto
- **Extracción con LLM**: Agentes especializados por tipo de documento (OpenAI/Anthropic)
- **Visión directa**: Si el OCR tiene baja confianza (<70%), usa el modelo multimodal
- **Validación**: Reglas de negocio configurables por tipo de documento
- **Pipeline unificado**: Una sola clase para procesar documentos

## Arquitectura

```
Documento → OCR → Clasificación → Extracción (LLM) → Validación → Resultado
                                      ↓
                              Si OCR < 70%
                                      ↓
                            Visión Directa (LLM)
```

### Flujo LangGraph

El orchestrator usa LangGraph para coordinar la extracción:

![LangGraph Workflow](docs/langgraph_workflow.png)

| Nodo | Descripción |
|------|-------------|
| check_ocr_quality | Evalúa confianza OCR. Si < 70% → usa visión directa |
| router | Selecciona el agente según tipo de documento |
| extract | Ejecuta extracción con agente especializado |
| validate | Valida schema y reglas de negocio |
| enrich | Normaliza datos (fechas, NIFs, etc.) |
| human_review_check | Determina si necesita revisión manual |

## Documentos Soportados

| Tipo | Agente | Campos principales |
|------|--------|-------------------|
| DNI | `DNIAgent` | nombre, apellidos, numero_dni, fecha_nacimiento, validez |
| Permiso Conducir | `PermisoAgent` | nombre, apellidos, numero_permiso, categorias, validez |
| Factura | `FacturaAgent` | emisor, receptor, nif, total, base_imponible, iva |

---

## Ejecución Local (Paso a Paso)

### 1. Requisitos del sistema

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr tesseract-ocr-spa poppler-utils

# macOS
brew install tesseract tesseract-lang poppler
```

### 2. Crear entorno virtual e instalar dependencias

```bash
# Clonar o ir al directorio del proyecto
cd insurance-doc-ai

# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows

# Instalar dependencias
pip install -e .
```

### 3. Configurar API key

El sistema soporta **Anthropic** u **OpenAI**. Configura al menos una:

```bash
# Opción A: Exportar directamente
export ANTHROPIC_API_KEY=sk-ant-api03-...
# o
export OPENAI_API_KEY=sk-...

# Opción B: Usar archivo .env
cp env.example .env
# Editar .env con tu API key
```

### 4. Añadir documentos de prueba

Coloca tus documentos (PDF, PNG, JPG) en la carpeta `data/raw/`:

```bash
# Ver qué hay en la carpeta
ls data/raw/

# Copiar tus propios documentos
cp ~/mis-documentos/dni.png data/raw/
cp ~/mis-documentos/factura.pdf data/raw/
```

### 5. Ejecutar la demo (sin base de datos)

```bash
# Procesar TODOS los documentos en data/raw/
python scripts/demo.py

# Procesar un archivo específico
python scripts/demo.py data/raw/demo.png

# Solo OCR y clasificación (sin usar LLM)
python scripts/demo.py --no-extraction
```

### 6. Ejecutar la demo CON base de datos PostgreSQL

Para guardar los resultados en PostgreSQL, sigue estos pasos:

**Paso 1: Asegúrate de que PostgreSQL está instalado y corriendo**

```bash
# Ubuntu/Debian - instalar si no lo tienes
sudo apt-get install postgresql postgresql-contrib

# Verificar que está corriendo
sudo systemctl status postgresql@14-main
# Si no está activo:
sudo systemctl start postgresql@14-main
```

**Paso 2: Crear la base de datos y configurar contraseña**

```bash
# Crear la base de datos
sudo -u postgres createdb insurance_docs

# Establecer contraseña del usuario postgres
sudo -u postgres psql -c "ALTER USER postgres PASSWORD 'postgres';"
```

**Paso 3: Exportar la variable de conexión**

```bash
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/insurance_docs
```

**Paso 4: Ejecutar el demo con guardado en BD**

```bash
python scripts/demo.py --save-db
```

La tabla se crea automáticamente en la primera ejecución.

### 7. Consultar la base de datos

```bash
# Listar documentos guardados
python scripts/demo.py --list

# Listar últimos 10
python scripts/demo.py --list 10

# Ver detalle de un documento por ID
python scripts/demo.py --get <id>

# Ver estadísticas generales
python scripts/demo.py --stats
```

**Ejemplo de salida con `--save-db`:**

```
============================================================
  INSURANCE DOC AI - Demo End-to-End
============================================================

  API Key: ✓ Configurada
  Base de datos: ✓ Conectada
  Documentos: 3
  💾 Guardando en base de datos

📄 factura.png (188.3 KB)
   OCR: 747 chars, 53% confianza
   Tipo: factura (95%)
   Extracción (visión): 90% confianza
      • emisor_nombre: Talleres Moreno
      • numero_factura: 2021-010
      • total_factura: 240.00
   💾 Guardado: f24024e1...

📄 dni.png (245.3 KB)
   OCR: 1523 chars, 78% confianza
   Tipo: dni (95%)
   Extracción (OCR): 85% confianza
      • nombre: JUAN
      • numero_dni: 12345678A
   💾 Guardado: a1b2c3d4...

============================================================
  RESUMEN
------------------------------------------------------------
  📊 Total documentos: 3
  ✅ Procesados correctamente: 3
  💾 Guardados en BD: 3

------------------------------------------------------------
  VERIFICACIÓN EN BASE DE DATOS
------------------------------------------------------------

  ID         Archivo                   Tipo         Confianza
  --------------------------------------------------------
  f24024e1   factura.png               factura      90%
  a1b2c3d4   dni.png                   dni          85%

  📁 Total documentos en BD: 3
============================================================
```

**Ejemplo de `--list`:**

```
======================================================================
  DOCUMENTOS EN BASE DE DATOS
======================================================================

  ID                                   Archivo              Tipo            Estado
  ------------------------------------------------------------------
  f24024e1-1d98-4f3b-826d-7f7c653ae   factura.png          factura         completed
  a1b2c3d4-5e6f-7a8b-9c0d-1e2f3a4b5   dni.png              dni             completed

  Total: 2 documentos
======================================================================
```

**Ejemplo de `--stats`:**

```
==================================================
  ESTADÍSTICAS DE BASE DE DATOS
==================================================

  Total documentos: 15
  ✅ Completados: 12
  ❌ Fallidos: 3
  ⏱️  Tiempo promedio: 2340ms

  Por tipo:
    • dni: 5
    • factura: 7
    • permiso_conducir: 3
==================================================
```

---

## Usar la API REST

### Levantar el servidor

```bash
# Desarrollo (con auto-reload)
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# O usar el Makefile
make run
```

### Endpoints disponibles

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| POST | `/api/v1/documents/process` | Procesa documento (async) |
| GET | `/api/v1/documents/{task_id}/status` | Estado de la tarea |
| POST | `/api/v1/documents/process/sync` | Procesa documento (sync) |
| GET | `/api/v1/health` | Health check |

### Ejemplos con curl

```bash
# Procesamiento asíncrono
curl -X POST http://localhost:8000/api/v1/documents/process \
  -F "file=@documento.pdf"

# Consultar estado
curl http://localhost:8000/api/v1/documents/{task_id}/status

# Procesamiento síncrono (espera el resultado)
curl -X POST http://localhost:8000/api/v1/documents/process/sync \
  -F "file=@documento.pdf"
```

---

## Uso Programático

### Pipeline completo

```python
import asyncio
from src.pipeline import DocumentPipeline

async def procesar():
    pipeline = DocumentPipeline()
    
    # Desde archivo local
    result = await pipeline.process_file("data/raw/factura.pdf")
    
    # Desde bytes (para APIs)
    result = await pipeline.process_bytes(content, "image/png", "dni.png")
    
    # Acceder a resultados
    print(result.document_type)         # DocumentType.FACTURA
    print(result.extracted_data)        # {"emisor_nombre": "...", ...}
    print(result.extraction_confidence) # 0.85
    print(result.errors)                # ["REGLA_FACTURA_001: ..."]

asyncio.run(procesar())
```

### Solo el orchestrator

```python
from src.extraction.orchestrator import DocumentExtractionOrchestrator
from src.classification.classifier import DocumentType

orchestrator = DocumentExtractionOrchestrator()

result = await orchestrator.process_document(
    image=image_bytes,
    ocr_text="texto extraído...",
    doc_type=DocumentType.FACTURA,
    ocr_confidence=0.85
)
```

---

## Reglas de Negocio

Las reglas se definen en `src/validation/business_rules.py` y se pueden activar/desactivar:

```python
from src.validation import get_all_rules, enable_rule

# Ver todas las reglas
rules = get_all_rules()

# Desactivar una regla específica
enable_rule("PERMISO_CONDUCIR", "REGLA_PERMISO_001", False)
```

### Reglas disponibles

| Documento | Código | Descripción |
|-----------|--------|-------------|
| DNI | REGLA_DNI_001 | DNI caducado |
| DNI | REGLA_DNI_002 | Edad de expedición < 14 años |
| Factura | REGLA_FACTURA_001 | Total no cuadra con base + IVA |
| Factura | REGLA_FACTURA_003 | Fecha emisión futura |
| Factura | REGLA_FACTURA_005 | Importe > 50.000€ (revisión) |
| Permiso | REGLA_PERMISO_001 | Permiso caducado |
| Permiso | REGLA_PERMISO_002 | Caduca en < 3 meses |
| Permiso | REGLA_PERMISO_004 | Sin categorías |

---

## Base de Datos PostgreSQL (Opcional)

El sistema puede guardar los resultados del procesamiento en PostgreSQL. **Sin configurar**, los resultados se guardan solo en memoria.

### Opción A: PostgreSQL local

```bash
# Instalar PostgreSQL
sudo apt-get install postgresql postgresql-contrib

# Crear base de datos
sudo -u postgres createdb insurance_docs

# Configurar variable de entorno
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/insurance_docs
```

### Opción B: Con Docker Compose (recomendado)

```bash
# Levantar PostgreSQL + API
cd infrastructure
docker-compose up -d

# Ver logs
docker-compose logs -f api

# Parar servicios
docker-compose down
```

La base de datos se crea automáticamente al iniciar la API.

### Endpoints adicionales con BD

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/api/v1/documents` | Lista documentos procesados |
| GET | `/api/v1/documents?status=completed` | Filtra por estado |

### Modelo de datos

```sql
-- Tabla: document_results
id                     VARCHAR(36) PRIMARY KEY
filename               VARCHAR(255)
status                 VARCHAR(20)  -- pending, processing, completed, failed
document_type          VARCHAR(50)
extracted_data         JSON
ocr_confidence         FLOAT
extraction_confidence  FLOAT
validation_errors      JSON
needs_review           BOOLEAN
created_at             TIMESTAMP
completed_at           TIMESTAMP
processing_time_ms     FLOAT
```

---

## Estructura del Proyecto

```
insurance-doc-ai/
├── src/
│   ├── api/                 # API REST (FastAPI)
│   │   └── main.py
│   ├── classification/      # Clasificador de documentos
│   │   └── classifier.py
│   ├── database/            # Persistencia PostgreSQL
│   │   ├── connection.py    # Configuración SQLAlchemy
│   │   ├── models.py        # Modelo DocumentResult
│   │   └── repository.py    # CRUD operations
│   ├── extraction/          # Extracción con LLM
│   │   ├── orchestrator.py  # LangGraph workflow
│   │   ├── llm_client.py    # Cliente OpenAI/Anthropic
│   │   └── agents/          # Agentes especializados
│   ├── ingestion/           # OCR
│   │   └── ocr_engine.py
│   ├── validation/          # Validación
│   │   ├── schema_validator.py
│   │   └── business_rules.py
│   └── pipeline.py          # Pipeline unificado
├── scripts/
│   └── demo.py              # Demo end-to-end
├── data/
│   └── raw/                 # Documentos de ejemplo
├── infrastructure/
│   ├── Dockerfile
│   └── docker-compose.yml   # PostgreSQL + API
└── pyproject.toml
```

---

## Configuración

Variables de entorno (`.env` o exportar):

```bash
# LLM - configurar al menos una
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...

# Base de datos (opcional - sin esto, resultados en memoria)
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/insurance_docs

# Opcional
LOG_LEVEL=INFO
```

## Modelos LLM Soportados

| Provider | Modelos |
|----------|---------|
| Anthropic | claude-sonnet-4-20250514, claude-3-5-haiku-20241022 |
| OpenAI | gpt-4o, gpt-4o-mini, gpt-4-turbo |

El sistema detecta automáticamente qué API key está configurada.

---

## Comandos Útiles (Makefile)

```bash
make install      # Instalar dependencias
make run          # Levantar API
make demo         # Ejecutar demo
make test         # Ejecutar tests
make lint         # Verificar código
make format       # Formatear código
make clean        # Limpiar cache
```
