from __future__ import annotations

import io
import logging
import mimetypes
from typing import BinaryIO, Iterable, List, Tuple

import numpy as np
from PIL import Image

LOGGER = logging.getLogger(__name__)

SUPPORTED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/tiff"}


def guess_mimetype(filename: str, content_type: str | None) -> str:
    if content_type:
        return content_type
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _pdf_to_images_pymupdf(file_bytes: bytes) -> List[np.ndarray]:
    """Convert PDF to images using PyMuPDF (does not require Poppler)"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF is required for PDF processing. Install it: pip install PyMuPDF")
    
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    images = []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        # High resolution for small QR codes
        mat = fitz.Matrix(3.5, 3.5)  # 3.5x zoom for maximum detail
        pix = page.get_pixmap(matrix=mat)
        # Convert to PIL Image
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        images.append(np.array(img))
    
    doc.close()
    return images


def _pdf_to_images_pdf2image(file_bytes: bytes) -> List[np.ndarray]:
    """Convert PDF to images using pdf2image (requires Poppler)"""
    try:
        from pdf2image import convert_from_bytes
    except ImportError:
        raise ImportError("pdf2image is required. Install it: pip install pdf2image")
    
    pages = convert_from_bytes(file_bytes)
    if not pages:
        raise ValueError("PDF file is empty or could not be converted")
    return [np.array(page.convert("RGB")) for page in pages]


def load_images_from_upload(file_bytes: bytes, mimetype: str) -> List[np.ndarray]:
    """Load images from uploaded file (PDF or image)"""
    if mimetype == "application/pdf":
        # Try PyMuPDF first (does not require Poppler)
        try:
            LOGGER.info("Attempting PDF conversion with PyMuPDF...")
            return _pdf_to_images_pymupdf(file_bytes)
        except Exception as pymupdf_error:
            LOGGER.warning("PyMuPDF failed: %s, trying pdf2image as fallback", pymupdf_error)
            # Fallback to pdf2image (may require Poppler)
            try:
                return _pdf_to_images_pdf2image(file_bytes)
            except Exception as pdf2image_error:
                error_msg = str(pdf2image_error)
                if "poppler" in error_msg.lower() or "pdftoppm" in error_msg.lower():
                    raise ValueError(
                        "PDF processing failed. Both PyMuPDF and pdf2image failed. "
                        "If using pdf2image, Poppler is required: "
                        "https://github.com/oschwartz10612/poppler-windows/releases. "
                        f"PyMuPDF error: {pymupdf_error}. "
                        f"pdf2image error: {error_msg}"
                    ) from pdf2image_error
                raise ValueError(
                    f"Failed to convert PDF to images. "
                    f"PyMuPDF error: {pymupdf_error}. "
                    f"pdf2image error: {error_msg}"
                ) from pdf2image_error
    
    if mimetype not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(f"Unsupported content type: {mimetype}")
    
    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return [np.array(image)]
    except Exception as e:
        raise ValueError(f"Failed to load image: {str(e)}") from e

