"""layout-md-ocr: Two-stage document layout segmentation (YOLOv8) + VLM-to-Markdown OCR."""

__version__ = "2.0.0"

from layout_md_ocr.settings import Settings, settings
from layout_md_ocr.utils.image import pad_to_multiple_of_28

__all__ = ["Settings", "__version__", "pad_to_multiple_of_28", "settings"]
