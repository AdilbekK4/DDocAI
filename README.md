# DDocAI - Document Intelligence Service

A FastAPI-based document intelligence service that automatically detects and extracts key elements from PDF documents and images, including QR codes, tables, signatures, and stamps.

## Features

- **QR Code Detection**: Uses QRDet (YOLO-based) for high-accuracy QR code detection, even for small codes
- **Table Extraction**: PaddleOCR PP-Structure for table detection and HTML content extraction
- **Signature Detection**: YOLO-based signature detection with configurable thresholds
- **Stamp Detection**: Combines Hugging Face model (Ooredoo-Group/ooredoo-stamp-detection) and YOLO for accurate stamp detection
- **High-Resolution Processing**: 3.5x DPI conversion for maximum detail, especially for small QR codes
- **Overlapping Object Support**: Handles cases where objects overlap (e.g., stamp on signature)

## Technology Stack

- **FastAPI**: Modern web framework for building APIs
- **QRDet**: YOLO-based QR code detection library
- **Hugging Face Transformers**: Pre-trained stamp detection model
- **Ultralytics YOLO**: Object detection for signatures, stamps, and tables
- **PaddleOCR**: Table structure recognition and extraction
- **PyMuPDF**: PDF to image conversion (no Poppler required)

## Quick Start

### Prerequisites

- Python 3.11+
- Virtual environment (recommended)

### Installation

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Service

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The service will be available at `http://127.0.0.1:8000`

### Web Interface

Open `http://127.0.0.1:8000` in your browser to access the web interface for uploading and viewing results.

## API Endpoints

### Health Check

```bash
GET /health
```

Returns service status.

### Upload Document

```bash
POST /upload
Content-Type: multipart/form-data

file: <PDF or image file>
```

**Response:**
- JSON with detected objects (QR codes, tables, signatures, stamps)
- Base64-encoded PNG images with bounding box annotations for each page
- Page numbers for each detection

## Model Configuration

### Custom Models

Place your trained YOLO models in the `models/` directory:

- `models/yolo_signatures.pt` - Signature detection
- `models/yolo_stamps.pt` - Stamp detection
- `models/yolo_tables.pt` - Table detection
- `models/yolo_universal.pt` - Universal model (all classes)

If custom models are not found, the service will use:
- Pretrained YOLOv8n for general object detection
- QRDet for QR code detection
- Hugging Face model for stamp detection

### Detection Thresholds

Default thresholds (configurable in `app/config.py`):

- **Signatures**: 0.05 (minimum for maximum recall)
- **Stamps**: 0.15 (YOLO) + 0.5 (Hugging Face)
- **Tables**: 0.15
- **QR Codes**: 0.3 (QRDet confidence)

## Project Structure

```
DDocAI/
├── app/
│   ├── __init__.py
│   ├── annotate.py      # Bounding box visualization
│   ├── config.py        # Configuration and model paths
│   ├── detectors.py     # Detection implementations
│   ├── main.py         # FastAPI application
│   ├── pipeline.py     # Processing pipeline
│   ├── schemas.py      # Pydantic models
│   └── utils.py        # PDF/image utilities
├── static/
│   └── index.html      # Web interface
├── models/             # YOLO model weights (not in git)
├── requirements.txt    # Python dependencies
└── README.md
```

## Processing Pipeline

1. **Upload**: Accept PDF or image file
2. **Conversion**: Convert PDF pages to high-resolution images (3.5x DPI)
3. **Detection**:
   - QR codes via QRDet (YOLO) with pyzbar fallback
   - Tables via PaddleOCR PP-Structure
   - Signatures via YOLO models
   - Stamps via Hugging Face + YOLO models
4. **Post-processing**: Filter false positives, handle overlapping objects
5. **Annotation**: Generate bounding boxes on images
6. **Response**: Return JSON with detections and annotated images

## Configuration

### Environment Variables

- `MODEL_DIR`: Custom directory for model weights (default: `models/`)

### Customization

- Adjust detection thresholds in `app/config.py`
- Modify PDF resolution in `app/utils.py` (currently 3.5x)
- Enable/disable detectors via `PipelineConfig` in `app/config.py`

## Limitations & Notes

- **PaddleOCR**: Heavy dependency but fully open-source
- **Model Loading**: Models are loaded on startup (first request may be slower)
- **Memory**: High-resolution processing (3.5x) requires more memory
- **Production**: For production use, consider:
  - Model caching
  - Task queue for async processing
  - Response caching
  - Comprehensive testing

## License

This project is open-source and available for use in hackathons and competitions.

## Acknowledgments

- QRDet: https://github.com/Eric-Canas/qrdet
- Hugging Face: Ooredoo-Group/ooredoo-stamp-detection
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
