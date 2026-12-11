# Handwritten Mathematical Symbol Recognizer

A full-stack ML web application for recognizing **369 LaTeX mathematical symbols** from handwritten canvas strokes or uploaded paper photos, powered by a PyTorch **SE-ResNet (`SymbolResNet` / `CosineSymbolResNet`)** trained on the **HASYv2** dataset (`models/hasyv2_best.pt`) with 5-view Test-Time Augmentation, a **FastAPI** inference backend, and a daylight tactile **HTML5 Canvas + KaTeX** studio frontend.

## Project Structure

```text
math-symbol-recognizer/
├── models/
│   └── hasyv2_best.pt          # Trained PyTorch checkpoint (arch, model_state, idx_to_latex)
├── inference/
│   ├── __init__.py
│   ├── model.py                # SEBasicBlock, SymbolResNet, CosineSymbolResNet & 5-view TTA
│   ├── preprocess.py           # Validation, Otsu+adaptive binarization, border removal, 24x24 thickness norm & 32x32 CoM alignment
│   ├── service.py              # InferenceService (Top-3 TTA predictions + symbol metadata enrichment)
│   ├── symbol_details.py       # Symbol metadata loader & rule-based fallback across all 369 classes
│   └── symbol_info.json        # Curated LaTeX symbol names, domains, significance, usage & examples
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI app (/api/v1/predict, /api/v1/health, static UI)
├── frontend/
│   └── index.html              # Daylight tactile canvas + Photo Mode + 32x32 Model Input preview + KaTeX Top-3 UI
├── docs/
│   └── LLD.md                  # Comprehensive Low-Level Design with Mermaid diagrams & evaluation notes
├── requirements.txt
└── README.md
```

## Setup & Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the server**:
   ```bash
   uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```

3. **Open the web app**:
   Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser, draw any mathematical symbol or upload a PNG/JPEG/WEBP image, and click **Predict** (or press `Enter`). Click any of the Top-3 prediction cards to inspect its **Symbol Significance & Usage** and copy its LaTeX command.

## API Endpoints

- `GET /api/v1/health` — Returns model readiness, loaded architecture (`SymbolResNet`), class count (`369`), and device (`cpu`).
- `POST /api/v1/predict` — Accepts `{"image": "<base64 PNG/JPEG/WEBP>", "top_k": 3}` (max `5 MB`, `16x16` to `4096x4096` px) and returns Top-3 LaTeX predictions with confidence percentages, `details` (`name`, `domain`, `significance`, `usage`, `example`), `32x32` `processed_preview`, blank-canvas detection, and low-confidence warnings.

See [docs/LLD.md](docs/LLD.md) for the full Low-Level Design, Mermaid diagrams, and preprocessing details.
