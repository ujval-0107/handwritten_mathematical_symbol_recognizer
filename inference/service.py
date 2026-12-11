from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional

import torch.nn as nn

from inference.model import load_model, predict_top_k
from inference.preprocess import BlankCanvasError, ImagePreprocessor
from inference.symbol_details import (
    DEFAULT_SYMBOL_INFO_PATH,
    SymbolDetails,
    get_symbol_details,
    load_symbol_info,
)


@dataclass
class PredictionItem:
    latex: str
    confidence: float
    class_idx: int
    details: SymbolDetails


@dataclass
class PredictionResult:
    is_blank: bool
    low_confidence: bool
    predictions: List[PredictionItem]
    inference_time_ms: float
    processed_preview: Optional[str] = None


class InferenceService:
    """Coordinates preprocessing, SymbolResNet Top-K TTA inference, and symbol metadata."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        symbol_info_path: str | Path = DEFAULT_SYMBOL_INFO_PATH,
        device: str = "cpu",
        confidence_threshold: float = 25.0,
    ) -> None:
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model: nn.Module
        self.idx_to_latex: dict[int, str]
        self.model, self.idx_to_latex = load_model(checkpoint_path, device=device)
        self.symbol_info = load_symbol_info(symbol_info_path)
        self.preprocessor = ImagePreprocessor()

    @property
    def num_classes(self) -> int:
        return len(self.idx_to_latex)

    def predict(self, image_base64: str, top_k: int = 3) -> PredictionResult:
        start = time.perf_counter()
        try:
            tensor, processed_preview = self.preprocessor.preprocess(image_base64)
        except BlankCanvasError:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                is_blank=True,
                low_confidence=False,
                predictions=[],
                inference_time_ms=round(elapsed_ms, 2),
                processed_preview=None,
            )

        tensor = tensor.to(self.device)
        raw_preds = predict_top_k(self.model, tensor, self.idx_to_latex, top_k=top_k)

        predictions = [
            PredictionItem(
                latex=latex,
                confidence=confidence,
                class_idx=class_idx,
                details=get_symbol_details(latex, self.symbol_info),
            )
            for latex, confidence, class_idx in raw_preds
        ]

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        low_confidence = predictions[0].confidence < self.confidence_threshold
        return PredictionResult(
            is_blank=False,
            low_confidence=low_confidence,
            predictions=predictions,
            inference_time_ms=round(elapsed_ms, 2),
            processed_preview=processed_preview,
        )
