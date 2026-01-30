# tests/integration/test_document_processing.py
"""
Tests de integración para el procesamiento de documentos.
"""
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


class TestDocumentProcessing:
    """Tests del endpoint de procesamiento de documentos."""

    def test_process_unsupported_file(self):
        """Test rechazo de archivo no soportado."""
        response = client.post(
            "/api/v1/documents/process",
            files={"file": ("doc.docx", b"fake content", "application/msword")}
        )
        assert response.status_code == 400

    def test_health_endpoint(self):
        """Test del endpoint de health check."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
