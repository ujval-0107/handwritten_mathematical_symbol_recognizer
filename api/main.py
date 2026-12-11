from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference.service import InferenceService

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "hasyv2_best.pt"
FRONTEND_DIR = BASE_DIR / "frontend"

inference_service: Optional[InferenceService] = None


class PredictRequest(BaseModel):
    image: str = Field(
        ...,
        description="Base64-encoded PNG, JPEG, or WEBP image (max 5 MB, 16x16 to 4096x4096 px)",
    )
    top_k: int = Field(default=3, ge=1, le=20, description="Number of top predictions (default: 3)")


class SymbolDetailsOut(BaseModel):
    name: str
    domain: str
    significance: str
    usage: str
    example: str


class PredictionOut(BaseModel):
    latex: str
    confidence: float
    class_idx: int
    details: SymbolDetailsOut


class PredictResponse(BaseModel):
    is_blank: bool
    low_confidence: bool
    message: Optional[str] = None
    inference_time_ms: float
    processed_preview: Optional[str] = None
    predictions: List[PredictionOut]


class HealthResponse(BaseModel):
    status: str
    arch: str
    num_classes: int
    device: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global inference_service
    inference_service = InferenceService(checkpoint_path=MODEL_PATH, device="cpu")
    yield
    inference_service = None


app = FastAPI(
    title="Handwritten Math Symbol Recognizer",
    version="2.1.0",
    description="HASYv2 SymbolResNet / CosineSymbolResNet inference API with 5-view TTA and Top-3 LaTeX output.",
    lifespan=lifespan,
)


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    if inference_service is None:
        raise HTTPException(status_code=503, detail="Inference service not initialized.")
    return HealthResponse(
        status="ok",
        arch=type(inference_service.model).__name__,
        num_classes=inference_service.num_classes,
        device=inference_service.device,
    )


@app.post("/api/v1/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    if inference_service is None:
        raise HTTPException(status_code=503, detail="Inference service not initialized.")

    try:
        result = inference_service.predict(request.image, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    message: Optional[str] = None
    if result.is_blank:
        message = "Canvas appears blank. Please draw a mathematical symbol."
    elif result.low_confidence:
        message = "Low confidence prediction. Try drawing the symbol larger or more clearly."

    return PredictResponse(
        is_blank=result.is_blank,
        low_confidence=result.low_confidence,
        message=message,
        inference_time_ms=result.inference_time_ms,
        processed_preview=result.processed_preview,
        predictions=[
            PredictionOut(
                latex=p.latex,
                confidence=p.confidence,
                class_idx=p.class_idx,
                details=SymbolDetailsOut(
                    name=p.details.name,
                    domain=p.details.domain,
                    significance=p.details.significance,
                    usage=p.details.usage,
                    example=p.details.example,
                ),
            )
            for p in result.predictions
        ],
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)
