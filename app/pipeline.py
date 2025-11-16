from __future__ import annotations

import logging
from typing import List

import numpy as np

from .annotate import annotate_image, image_to_base64
from .config import PipelineConfig
from .detectors import Detection, DetectorSuite
from .schemas import DocumentResponse
from .utils import load_images_from_upload

LOGGER = logging.getLogger(__name__)


class DocumentProcessor:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.default()
        self.detector_suite = DetectorSuite(self.config)


    def process(self, file_bytes: bytes, mimetype: str, filename: str = "document") -> DocumentResponse:
        try:
            images = load_images_from_upload(file_bytes, mimetype)
        except Exception as e:
            LOGGER.error("Failed to load images from upload: %s", e)
            raise ValueError(f"Failed to load document: {str(e)}") from e

        if not images:
            raise ValueError("No images extracted from document")

        # Используем имя файла как ключ (с расширением, как в примере)
        file_key = filename if filename else "document.pdf"
        
        # Формируем ответ в новом формате
        result: DocumentResponse = {
            file_key: {}
        }
        
        for idx, image in enumerate(images):
            try:
                LOGGER.info("Processing page %d, shape: %s", idx, image.shape)
                detections = self.detector_suite.detect_all(image)
                LOGGER.info("Found %d detections on page %d", len(detections), idx)
                
                page_num = idx + 1  # Нумерация страниц с 1
                page_key = f"page_{page_num}"
                
                width = int(image.shape[1])
                height = int(image.shape[0])
                
                # Формируем аннотации в нужном формате
                annotations = []
                for ann_idx, det in enumerate(detections):
                    try:
                        # Конвертируем bbox из x1, y1, x2, y2 в x, y, width, height
                        x1, y1, x2, y2 = det.bbox.astype(float)
                        bbox_x = float(x1)
                        bbox_y = float(y1)
                        bbox_width = float(x2 - x1)
                        bbox_height = float(y2 - y1)
                        area = bbox_width * bbox_height
                        
                        # Нормализуем категорию
                        category = det.type.lower()
                        if category not in ["qr", "table", "stamp", "signature"]:
                            category = det.type  # Оставляем как есть если неизвестный тип
                        
                        annotation_id = ann_idx + 1
                        annotation_key = f"annotation_{annotation_id}"
                        
                        annotation_obj = {
                            annotation_key: {
                                "category": category,
                                "bbox": {
                                    "x": round(bbox_x, 2),
                                    "y": round(bbox_y, 2),
                                    "width": round(bbox_width, 2),
                                    "height": round(bbox_height, 2)
                                },
                                "area": round(area, 3)
                            }
                        }
                        annotations.append(annotation_obj)
                    except Exception as e:
                        LOGGER.warning("Failed to convert detection to annotation: %s, error: %s", det, e)
                        continue
                
                # Генерируем аннотированное изображение
                annotated = annotate_image(image, tuple(detections))
                annotated_image_b64 = image_to_base64(annotated)
                
                # Формируем данные страницы
                result[file_key][page_key] = {
                    "annotations": annotations,
                    "page_size": {
                        "width": width,
                        "height": height
                    },
                    "annotated_image_b64": annotated_image_b64
                }
                
            except Exception as e:
                LOGGER.error("Failed to process page %d: %s", idx, e)
                import traceback
                traceback.print_exc()
                raise RuntimeError(f"Failed to process page {idx}: {str(e)}") from e

        return result

