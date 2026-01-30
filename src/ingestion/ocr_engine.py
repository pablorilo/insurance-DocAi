# src/ingestion/ocr_engine.py
"""
Motor OCR multi-engine para extracción de texto de documentos.
Versión ligera con Tesseract como default.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Union
import asyncio

import cv2
import numpy as np
import pytesseract


class OCREngine(Enum):
    TESSERACT = "tesseract"
    EASYOCR = "easyocr"  # Requiere PyTorch


@dataclass
class OCRResult:
    text: str
    confidence: float
    bounding_boxes: list[dict]
    engine_used: str
    processing_time: float


class BaseOCREngine(ABC):
    @abstractmethod
    async def extract_text(self, image: np.ndarray) -> OCRResult:
        pass


class TesseractEngine(BaseOCREngine):
    """OCR con Tesseract (ligero, sin GPU)"""
    
    def __init__(self, lang: str = "spa+eng"):
        self.lang = lang
        self.config = '--oem 3 --psm 6'
        
    async def extract_text(self, image: np.ndarray) -> OCRResult:
        import time
        start = time.time()
        
        # Preprocesamiento
        processed = self._preprocess(image)
        
        # Ejecutar en thread pool (pytesseract es síncrono)
        loop = asyncio.get_event_loop()
        data, text = await loop.run_in_executor(
            None,
            self._run_tesseract,
            processed
        )
        
        # Extraer bounding boxes y confianza
        bboxes = []
        confidences = []
        for i in range(len(data['text'])):
            conf = int(data['conf'][i])
            if conf > 0:
                bboxes.append({
                    'text': data['text'][i],
                    'x': data['left'][i],
                    'y': data['top'][i],
                    'w': data['width'][i],
                    'h': data['height'][i],
                    'conf': conf
                })
                confidences.append(conf)
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        return OCRResult(
            text=text,
            confidence=avg_confidence / 100,
            bounding_boxes=bboxes,
            engine_used="tesseract",
            processing_time=time.time() - start
        )
    
    def _run_tesseract(self, image: np.ndarray) -> tuple[dict, str]:
        """Ejecuta Tesseract (síncrono)"""
        data = pytesseract.image_to_data(
            image,
            lang=self.lang,
            config=self.config,
            output_type=pytesseract.Output.DICT
        )
        text = pytesseract.image_to_string(
            image,
            lang=self.lang,
            config=self.config
        )
        return data, text
    
    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocesamiento para mejorar OCR"""
        # Convertir a escala de grises
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Binarización adaptativa
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Eliminación de ruido
        denoised = cv2.fastNlMeansDenoising(binary)
        
        # Corrección de rotación
        denoised = self._deskew(denoised)
        
        return denoised
    
    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Corrige la rotación del documento"""
        coords = np.column_stack(np.where(image > 0))
        if len(coords) == 0:
            return image
            
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
            
        if abs(angle) > 0.5:
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                image, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
            return rotated
        return image


class EasyOCREngine(BaseOCREngine):
    """OCR con EasyOCR (requiere PyTorch)"""
    
    def __init__(self, langs: list[str] = None, gpu: bool = False):
        try:
            import easyocr
            self.reader = easyocr.Reader(
                langs or ['es', 'en'],
                gpu=gpu
            )
            self.available = True
        except ImportError:
            self.available = False
            print("⚠️  EasyOCR no disponible. Instala con: pip install easyocr")
        
    async def extract_text(self, image: np.ndarray) -> OCRResult:
        if not self.available:
            raise RuntimeError("EasyOCR no está instalado")
            
        import time
        start = time.time()
        
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self.reader.readtext(image)
        )
        
        text_parts = []
        bboxes = []
        confidences = []
        
        for (bbox, text, conf) in results:
            text_parts.append(text)
            bboxes.append({
                'text': text,
                'bbox': bbox,
                'conf': conf
            })
            confidences.append(conf)
        
        return OCRResult(
            text=' '.join(text_parts),
            confidence=sum(confidences) / len(confidences) if confidences else 0,
            bounding_boxes=bboxes,
            engine_used="easyocr",
            processing_time=time.time() - start
        )


class MultiEngineOCR:
    """
    Motor OCR que puede usar múltiples engines.
    Por defecto usa Tesseract (ligero, sin PyTorch).
    """
    
    def __init__(self, use_easyocr: bool = False):
        self.engines = {
            OCREngine.TESSERACT: TesseractEngine(),
        }
        
        # EasyOCR es opcional (requiere PyTorch)
        if use_easyocr:
            easyocr_engine = EasyOCREngine(gpu=False)
            if easyocr_engine.available:
                self.engines[OCREngine.EASYOCR] = easyocr_engine
        
    async def extract_text(
        self,
        image: Union[str, np.ndarray],
        primary_engine: OCREngine = OCREngine.TESSERACT,
        fallback_threshold: float = 0.5
    ) -> OCRResult:
        """
        Extrae texto usando engine primario con fallback opcional.
        
        Args:
            image: Ruta a imagen o array numpy
            primary_engine: Engine a usar (default: Tesseract)
            fallback_threshold: Si confianza < threshold, intenta otro engine
            
        Returns:
            OCRResult con texto extraído
        """
        # Cargar imagen si es path
        if isinstance(image, str):
            image = cv2.imread(image)
            
        if image is None:
            return OCRResult(
                text="",
                confidence=0.0,
                bounding_boxes=[],
                engine_used="none",
                processing_time=0.0
            )
            
        # Usar engine primario
        engine = self.engines.get(primary_engine)
        if not engine:
            engine = self.engines[OCREngine.TESSERACT]
            
        result = await engine.extract_text(image)
        
        # Si confianza baja y hay otros engines, intentar ensemble
        if result.confidence < fallback_threshold and len(self.engines) > 1:
            return await self._ensemble_extraction(image)
            
        return result
    
    async def _ensemble_extraction(self, image: np.ndarray) -> OCRResult:
        """Combina resultados de múltiples engines"""
        import time
        start = time.time()
        
        # Ejecutar todos los engines en paralelo
        tasks = [
            engine.extract_text(image)
            for engine in self.engines.values()
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filtrar errores y seleccionar mejor resultado
        valid_results = [r for r in results if isinstance(r, OCRResult)]
        
        if not valid_results:
            return OCRResult(
                text="",
                confidence=0.0,
                bounding_boxes=[],
                engine_used="ensemble_failed",
                processing_time=time.time() - start
            )
        
        best_result = max(valid_results, key=lambda r: r.confidence)
        best_result.processing_time = time.time() - start
        best_result.engine_used = f"ensemble (selected: {best_result.engine_used})"
        
        return best_result
