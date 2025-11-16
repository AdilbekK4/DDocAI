from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from pyzbar.pyzbar import Decoded, decode

from .config import PipelineConfig, YoloModelConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class Detection:
    type: str
    bbox: np.ndarray  # (x1, y1, x2, y2)
    confidence: Optional[float] = None
    data: Optional[Dict[str, str]] = None


class QRCodeDetector:
    def __init__(self):
        """Initialize QRDet - YOLO model specifically trained for QR code detection"""
        try:
            from qrdet import QRDetector
            self.qrdet = QRDetector(model_size='l')  # Large model for maximum accuracy
            self.use_qrdet = True
            LOGGER.info("QRDet initialized (LARGE model for maximum accuracy)")
        except Exception as e:
            LOGGER.warning("QRDet not available, falling back to pyzbar: %s", e)
            self.use_qrdet = False
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Detect QR codes using QRDet (YOLO) or pyzbar as fallback"""
        detections: List[Detection] = []
        
        if self.use_qrdet:
            try:
                qr_detections = self.qrdet.detect(
                    image=image, 
                    is_bgr=False,  # RGB format from PIL
                    confidence=0.3  # Optimal balance between precision and recall
                )
                
                for det in qr_detections:
                    x1, y1, x2, y2 = det['bbox_xyxy']
                    confidence = det['confidence']
                    
                    # Try to decode QR code content
                    qr_data = ""
                    try:
                        qr_region = image[y1:y2, x1:x2]
                        decoded = decode(qr_region)
                        if decoded:
                            qr_data = decoded[0].data.decode("utf-8", errors="ignore")
                    except Exception:
                        pass
                    
                    bbox = np.array([int(x1), int(y1), int(x2), int(y2)])
                    detections.append(
                        Detection(
                            type="qr",
                            bbox=bbox,
                            confidence=float(confidence),
                            data={"text": qr_data} if qr_data else {},
                        )
                    )
                
                LOGGER.info(f"QRDet found {len(detections)} QR codes")
                return detections
                
            except Exception as e:
                LOGGER.warning("QRDet detection failed: %s", e)
        
        # Fallback to pyzbar if QRDet is not available
        try:
            qr_results: List[Decoded] = decode(image)
            for result in qr_results:
                qr_data = result.data.decode("utf-8", errors="ignore")
                (x, y, w, h) = result.rect.left, result.rect.top, result.rect.width, result.rect.height
                bbox = np.array([x, y, x + w, y + h])
                detections.append(
                    Detection(
                        type="qr",
                        bbox=bbox,
                        confidence=0.95,
                        data={"text": qr_data},
                    )
                )
        except Exception as e:
            LOGGER.warning("pyzbar detection failed: %s", e)
        
        return detections


class HuggingFaceStampDetector:
    """
    Stamp detector based on Hugging Face model Ooredoo-Group/ooredoo-stamp-detection
    """
    def __init__(self):
        """Initialize Hugging Face model for stamp detection"""
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            self.processor = AutoImageProcessor.from_pretrained("Ooredoo-Group/ooredoo-stamp-detection")
            self.model = AutoModelForObjectDetection.from_pretrained("Ooredoo-Group/ooredoo-stamp-detection")
            self.model.eval()  # Inference mode
            self.use_hf = True
            LOGGER.info("Hugging Face stamp detector initialized")
        except Exception as e:
            LOGGER.warning("HF stamp detector not available: %s", e)
            self.use_hf = False
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Detect stamps using Hugging Face model with false positive filtering"""
        detections: List[Detection] = []
        
        if not self.use_hf:
            return detections
        
        try:
            # Convert numpy array to PIL Image
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)
            img_h, img_w = image.shape[:2]
            
            # Run inference
            inputs = self.processor(images=pil_image, return_tensors="pt")
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Post-process results
            target_sizes = torch.tensor([pil_image.size[::-1]])
            results = self.processor.post_process_object_detection(
                outputs, 
                target_sizes=target_sizes,
                threshold=0.5  # Higher threshold to reduce false positives
            )[0]
            
            # Convert to our format with filtering
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                x1, y1, x2, y2 = box.tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Filter by size and shape
                w = x2 - x1
                h = y2 - y1
                area = w * h
                img_area = img_w * img_h
                area_ratio = area / img_area if img_area > 0 else 0
                aspect_ratio = w / h if h > 0 else 0
                
                # Stamps are usually:
                # 1. Not too large (max 15% of image)
                # 2. Approximately square or round (aspect ratio 0.5-2.0)
                # 3. Not too small (min 0.3% of image)
                # 4. High confidence (>0.5)
                
                # Filter out tables and text
                if area_ratio > 0.15:  # Too large - likely a table
                    LOGGER.debug(f"Filtered out: too large (area_ratio={area_ratio:.3f})")
                    continue
                
                if area_ratio < 0.003:  # Too small
                    LOGGER.debug(f"Filtered out: too small (area_ratio={area_ratio:.3f})")
                    continue
                
                if aspect_ratio < 0.5 or aspect_ratio > 2.0:  # Not square/round
                    LOGGER.debug(f"Filtered out: wrong aspect ratio ({aspect_ratio:.2f})")
                    continue
                
                bbox = np.array([x1, y1, x2, y2])
                detections.append(
                    Detection(
                        type="stamp",
                        bbox=bbox,
                        confidence=float(score),
                    )
                )
            
            LOGGER.info(f"HF stamp detector found {len(detections)} stamps (after filtering)")
            
        except Exception as e:
            LOGGER.warning("HF stamp detection failed: %s", e)
        
        return detections


class HeuristicStampDetector:
    """
    Simple heuristic stamp detection based on circular and rectangular contour search.
    Works as fallback if YOLO model is not available.
    """
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Search for circular and rectangular regions that might be stamps"""
        detections: List[Detection] = []
        
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.copy()
            
            h, w = gray.shape
            
            # Apply binarization
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Invert to find dark objects on light background
            binary = cv2.bitwise_not(binary)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                # Filter by size (stamps usually 1000-30000 pixels)
                if area < 1000 or area > 30000:
                    continue
                
                # Get bounding box
                x, y, w_rect, h_rect = cv2.boundingRect(contour)
                
                # Check if approximately square or round (aspect ratio close to 1)
                aspect_ratio = w_rect / h_rect if h_rect > 0 else 0
                if aspect_ratio < 0.6 or aspect_ratio > 1.7:
                    continue
                
                # Check contour circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    # Round stamps have circularity > 0.7
                    # Rectangular stamps have circularity > 0.5
                    if circularity > 0.5:
                        bbox = np.array([x, y, x + w_rect, y + h_rect])
                        detections.append(
                            Detection(
                                type="stamp",
                                bbox=bbox,
                                confidence=min(0.6, circularity),  # Low confidence for heuristics
                            )
                        )
        except Exception as e:
            LOGGER.warning("Heuristic stamp detection failed: %s", e)
        
        return detections


class HeuristicSignatureDetector:
    """
    Simple heuristic signature detection.
    Searches for regions at the bottom of document with characteristic textures.
    """
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Search for regions that might be signatures (usually at bottom of document)"""
        detections: List[Detection] = []
        
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.copy()
            
            h, w = gray.shape
            
            # Signatures are usually in the bottom third of document
            bottom_region = gray[int(h * 0.66):, :]
            region_h, region_w = bottom_region.shape
            
            if region_h < 50 or region_w < 100:
                return detections
            
            # Apply edge detector to find characteristic signature textures
            edges = cv2.Canny(bottom_region, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Group nearby contours
            signature_candidates = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if 500 < area < 8000:  # Signatures are usually this size
                    x, y, w_rect, h_rect = cv2.boundingRect(contour)
                    # Check aspect ratio (signatures are usually horizontal)
                    aspect_ratio = w_rect / h_rect if h_rect > 0 else 0
                    if aspect_ratio > 1.5:  # Only horizontal regions
                        # Shift coordinates back to full image
                        y += int(h * 0.66)
                        signature_candidates.append((x, y, w_rect, h_rect))
            
            # Merge nearby regions
            if signature_candidates:
                # Take the largest region or merge several
                signature_candidates.sort(key=lambda c: c[2] * c[3], reverse=True)
                x, y, w_rect, h_rect = signature_candidates[0]
                
                # Expand region slightly
                padding = 10
                x = max(0, x - padding)
                y = max(0, y - padding)
                w_rect = min(w - x, w_rect + 2 * padding)
                h_rect = min(h - y, h_rect + 2 * padding)
                
                bbox = np.array([x, y, x + w_rect, y + h_rect])
                detections.append(
                    Detection(
                        type="signature",
                        bbox=bbox,
                        confidence=0.5,  # Low confidence for heuristics
                    )
                )
        except Exception as e:
            LOGGER.warning("Heuristic signature detection failed: %s", e)
        
        return detections


class PaddleTableExtractor:
    """
    Wraps PaddleOCR PP-Structure to extract table regions along with text content.
    """

    def __init__(self) -> None:
        try:
            from paddleocr import PPStructure  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "paddleocr is required for table extraction. Make sure it is installed."
            ) from exc

        self.engine = PPStructure(show_log=False, layout=True, ocr=True, table=True)

    def detect(self, image: np.ndarray) -> List[Detection]:
        try:
            bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            result = self.engine(bgr_image)
            detections: List[Detection] = []
            for item in result:
                if item.get("type") != "table":
                    continue
                try:
                    bbox = np.array(item["bbox"])
                    table_html = item.get("res", [{}])[0].get("html", "")
                    detections.append(
                        Detection(
                            type="table",
                            bbox=bbox,
                            confidence=item.get("score", 0.5),
                            data={"html": table_html},
                        )
                    )
                except Exception as e:
                    LOGGER.warning("Failed to process table item: %s", e)
                    continue
            return detections
        except Exception as e:
            LOGGER.error("PaddleOCR table extraction failed: %s", e)
            return []  # Возвращаем пустой список вместо падения


class YoloObjectDetector:
    def __init__(self, config: YoloModelConfig) -> None:
        from ultralytics import YOLO

        self.name = config.name
        self.score_threshold = config.score_threshold
        self.iou_threshold = config.iou_threshold
        weights_path = Path(config.weights)

        # Для предобученных моделей (yolov8n.pt и т.д.) YOLO скачает их автоматически
        # Проверяем только пользовательские модели
        if not weights_path.exists() and not str(weights_path).startswith(("yolo", "yolov")):
            LOGGER.warning("Weights for %s not found at %s. Detector disabled.", self.name, weights_path)
            self.model = None
            return

        try:
            self.model = YOLO(str(weights_path))
            LOGGER.info("Loaded YOLO model: %s", weights_path)
        except Exception as e:
            LOGGER.warning("Failed to load YOLO model %s: %s", weights_path, e)
            self.model = None

    def detect(self, image: np.ndarray) -> List[Detection]:
        if self.model is None:
            return []

        try:
            # Use higher iou_threshold to preserve overlapping objects
            # and agnostic_nms=False to avoid merging objects of different classes
            results = self.model.predict(
                image, 
                conf=self.score_threshold, 
                iou=self.iou_threshold, 
                verbose=False,
                agnostic_nms=False,  # Don't merge objects of different classes
                max_det=300  # Increased detection limit
            )
            detections: List[Detection] = []
            
            for result in results:
                if not hasattr(result, "boxes") or result.boxes is None:
                    continue
                    
                h, w = image.shape[:2]
                
                for box in result.boxes:
                    bbox = box.xyxy[0].cpu().numpy()
                    score = float(box.conf[0].cpu().item())
                    label_idx = int(box.cls[0].cpu().item()) if box.cls is not None else 0
                    label_name = self.model.names.get(label_idx, self.name)  # type: ignore[attr-defined]
                    
                    # Map class name to our detection type
                    if self.name in ["signature", "stamp", "table"]:
                        # Use model name as type
                        detection_type = self.name
                    elif self.name == "universal":
                        # Universal trained model - map classes directly
                        # Classes: 0=qr, 1=table, 2=stamp, 3=signature
                        class_map = {0: "qr", 1: "table", 2: "stamp", 3: "signature"}
                        detection_type = class_map.get(label_idx, label_name.lower() if label_name else "unknown")
                    elif self.name == "general":
                        # For pretrained model, filter and map classes
                        mapped_type = self._map_general_class_to_type(label_name, bbox, w, h)
                        if mapped_type is None:
                            continue  # Skip irrelevant objects
                        detection_type = mapped_type
                    else:
                        # For other models, use class name or model name
                        detection_type = label_name.lower() if label_name else self.name
                    
                    detections.append(
                        Detection(
                            type=detection_type,
                            bbox=bbox,
                            confidence=score,
                        )
                    )
            return detections
        except Exception as e:
            LOGGER.error("YOLO detection failed: %s", e)
            return []
    
    def _map_general_class_to_type(self, class_name: str, bbox: np.ndarray, img_w: int, img_h: int) -> Optional[str]:
        """
        Map pretrained YOLO model classes to our types (stamp, signature).
        Relaxed filtering to find all objects, including overlapping ones.
        """
        x1, y1, x2, y2 = bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        bbox_area = bbox_w * bbox_h
        img_area = img_w * img_h
        area_ratio = bbox_area / img_area if img_area > 0 else 0
        
        # Stamps: usually round or square
        # Extended criteria to find all stamps, even overlapping
        aspect_ratio = bbox_w / bbox_h if bbox_h > 0 else 0
        is_square_like = 0.4 <= aspect_ratio <= 2.0
        
        # Wider size range to account for overlaps
        if is_square_like and 0.002 <= area_ratio <= 0.15:
            return "stamp"
        
        # Signatures: can be anywhere, not just at bottom
        # Extended criteria
        is_horizontal = aspect_ratio > 1.2
        
        # Signatures can be anywhere (to account for overlaps)
        if is_horizontal and 0.005 <= area_ratio <= 0.2:
            return "signature"
        
        # Return None for other objects (exclude from results)
        return None


class DetectorSuite:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.qr_detector = QRCodeDetector() if config.qr_detector_enabled else None

        self.yolo_detectors = {
            name: YoloObjectDetector(model_cfg)
            for name, model_cfg in config.yolo_models.items()
        }

        self.table_extractor: Optional[PaddleTableExtractor]
        if config.paddle_table_enabled:
            try:
                self.table_extractor = PaddleTableExtractor()
            except RuntimeError as exc:
                LOGGER.warning("Could not initialize PaddleOCR table extractor: %s", exc)
                self.table_extractor = None
        else:
            self.table_extractor = None
        
        # Hugging Face stamp detector
        self.hf_stamp_detector = HuggingFaceStampDetector()
        
        # Heuristic detectors as fallback for maximum coverage
        self.heuristic_stamp_detector = HeuristicStampDetector()
        self.heuristic_signature_detector = HeuristicSignatureDetector()

    def detect_all(self, image: np.ndarray) -> List[Detection]:
        detections: List[Detection] = []

        # QR-коды
        if self.qr_detector:
            try:
                detections.extend(self.qr_detector.detect(image))
            except Exception as e:
                LOGGER.warning("QR detector failed: %s", e)

        # Таблицы
        if self.table_extractor:
            try:
                detections.extend(self.table_extractor.detect(image))
            except Exception as e:
                LOGGER.warning("Table extractor failed: %s", e)

        # YOLO detectors (use pretrained or custom models)
        for name, detector in self.yolo_detectors.items():
            try:
                yolo_detections = detector.detect(image)
                detections.extend(yolo_detections)
                LOGGER.info("YOLO detector '%s' found %d objects", name, len(yolo_detections))
            except Exception as e:
                LOGGER.warning("YOLO detector %s failed: %s", name, e)
        
        # Hugging Face stamp detector (always runs, independent of YOLO)
        try:
            hf_stamps = self.hf_stamp_detector.detect(image)
            detections.extend(hf_stamps)
        except Exception as e:
            LOGGER.warning("HF stamp detector failed: %s", e)
        
        # Heuristic detectors are disabled - using only YOLO and HF for accuracy
        # This prevents false positives and response overload

        return detections

