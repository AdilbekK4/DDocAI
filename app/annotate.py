from __future__ import annotations

import base64
import io
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image

from .detectors import Detection

COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "qr": (0, 255, 0),        # Зеленый для QR-кодов
    "table": (255, 0, 0),     # Красный для таблиц
    "stamp": (255, 0, 255),   # Пурпурный для печатей
    "signature": (0, 0, 255), # Синий для подписей
}

# Цвет по умолчанию для неизвестных типов
DEFAULT_COLOR = (255, 0, 0)  # Красный


def annotate_image(image: np.ndarray, detections: Tuple[Detection, ...]) -> np.ndarray:
    """Аннотирует изображение, обводя найденные объекты цветными прямоугольниками"""
    # Убеждаемся, что изображение в формате RGB (OpenCV работает с BGR)
    if len(image.shape) == 3:
        # Конвертируем RGB -> BGR для OpenCV
        annotated = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
    else:
        annotated = image.copy()
    
    if len(detections) == 0:
        # Если нет детекций, просто возвращаем изображение
        if len(image.shape) == 3:
            return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return annotated
    
    h, w = annotated.shape[:2]
    
    for det in detections:
        try:
            # Определяем цвет в зависимости от типа (BGR формат для OpenCV)
            color_bgr = COLOR_MAP.get(det.type.lower(), DEFAULT_COLOR)
            # Конвертируем RGB -> BGR
            color = (color_bgr[2], color_bgr[1], color_bgr[0]) if len(annotated.shape) == 3 else color_bgr
            
            # Получаем координаты bounding box
            x1, y1, x2, y2 = det.bbox.astype(int)
            
            # Убеждаемся, что координаты в пределах изображения и валидны
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(x1 + 1, min(int(x2), w))
            y2 = max(y1 + 1, min(int(y2), h))
            
            # Проверяем, что прямоугольник валиден
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Рисуем толстый прямоугольник (толщина зависит от размера изображения)
            thickness = max(3, int(min(w, h) / 300))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            
            # Добавляем подпись с типом и уверенностью
            label = det.type.upper()
            if det.confidence is not None:
                label = f"{label} {det.confidence:.2f}"
            
            # Фон для текста для лучшей читаемости
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, min(w, h) / 1000)
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, 2
            )
            
            # Позиция текста (над прямоугольником или внутри, если не помещается)
            text_y = y1 - 10
            if text_y < text_height:
                text_y = y1 + text_height + 10
            
            # Рисуем полупрозрачный фон для текста
            overlay = annotated.copy()
            cv2.rectangle(
                overlay,
                (x1, text_y - text_height - 5),
                (x1 + text_width + 10, text_y + 5),
                color,
                -1,
            )
            cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)
            
            # Рисуем текст
            cv2.putText(
                annotated,
                label,
                (x1 + 5, text_y),
                font,
                font_scale,
                (255, 255, 255),  # Белый текст для контраста
                2,
            )
        except Exception as e:
            import logging
            logging.warning(f"Failed to annotate detection {det}: {e}")
            continue
    
    # Конвертируем обратно в RGB для возврата
    if len(annotated.shape) == 3:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    
    return annotated


def image_to_base64(image: np.ndarray) -> str:
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

