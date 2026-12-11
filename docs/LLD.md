# Low-Level Design (LLD): Identifying Handwritten Mathematical Symbols

## 1. System Architecture & Folder Structure

The system is designed as a modular, single-server ML web application separating model artifacts, preprocessing and inference logic, the HTTP API layer, the browser-based drawing/upload frontend, and architectural documentation.

```text
math-symbol-recognizer/
├── models/
│   └── hasyv2_best.pt          # Trained PyTorch checkpoint (arch, model_state, idx_to_latex)
├── inference/
│   ├── __init__.py             # Package exports
│   ├── model.py                # SEBasicBlock, SymbolResNet, CosineSymbolResNet, 5-view TTA, CPU loader
│   ├── preprocess.py           # Validation, adaptive binarization, 24x24 thickness norm & 32x32 CoM alignment
│   └── service.py              # InferenceService orchestrating preprocessing + Top-3 TTA prediction
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI application, /api/v1/predict (Top-3), /api/v1/health, static hosting
├── frontend/
│   └── index.html              # Daylight tactile Swiss canvas + image upload + KaTeX Top-3 UI
├── docs/
│   └── LLD.md                  # Low-Level Design specification (this document)
├── requirements.txt            # Python dependencies
└── README.md                   # Setup, architecture overview, and run instructions
```

---

## 2. Dataset & Preprocessing Pipeline (HASYv2)

### 2.1 Training Dataset & Augmentation Strategy
The model is trained on the **HASYv2** dataset:
- **Scale & Format**: 168,233 grayscale images of size `32x32` pixels across **369** LaTeX mathematical symbol classes (`0` to `368`).
- **Ink Convention**: Pure black ink (`0`) on pure white background (`255`), normalized to `[0.0, 1.0]` float32 tensors of shape `(1, 32, 32)`.
- **Train/Test Split**: Stratified ~90% / ~10% split (~151,000 training images / ~17,000 test images) across all 369 classes.
- **Class Imbalance Handling**: HASYv2 exhibits heavy class imbalance; training uses inverse-frequency class weighting in `CrossEntropyLoss` to prevent majority-class dominance.
- **Safe Affine Augmentations (No Flips)**: Small random rotations, translations, and slight scaling with white (`255`) fill. **No horizontal or vertical flips** are applied because flips invert symbol semantics (`b` ↔ `d`, `p` ↔ `q`, `<` ↔ `>`, `\subset` ↔ `\supset`, `6` ↔ `9`).

### 2.2 Live Canvas & Upload Preprocessing (`ImagePreprocessor`)
Both drawn canvas strokes and uploaded paper photos undergo deterministic validation and geometric normalization:

1. **Upload Validation & Size Checks** (enforced client-side in `frontend/index.html` and server-side in `ImagePreprocessor._decode_base64_image`, returning HTTP `400` on violation):
   - **Maximum File Size**: `5 MB` (`5,242,880` bytes).
   - **Allowed Formats**: `PNG`, `JPEG`, and `WEBP`.
   - **Resolution Bounds**: Minimum `16x16` pixels and maximum `4096x4096` pixels.
2. **Decode, EXIF Transpose & Alpha Compositing**:
   - Apply `ImageOps.exif_transpose()`, composite transparent images onto white `(255, 255, 255)`, convert to grayscale, and downscale images with longest side `> 384` px via `cv2.INTER_AREA` so thresholding remains scale-invariant.
3. **Border-Safe Binarization & Artifact Removal**:
   - Invert dark-mode screenshots (`median < 127`), reject blank/uniform frames (`max - min < 20`), apply `cv2.GaussianBlur((3, 3), 0)`, and combine **Otsu thresholding** (`THRESH_BINARY + THRESH_OTSU`) with **Adaptive Gaussian thresholding** (`blockSize=31, C=28`) via `cv2.bitwise_or` (preserving dark solid stroke cores `< 80` on bright paper) so light-gray paper and shadows become pure white (`255`).
   - Run `cv2.connectedComponentsWithStats` on `(255 - binary)` and discard any component touching the outer `2px` border (eliminating paper edges and frame boundaries) as well as tiny specks (`area < 12` pixels).
4. **Aspect-Ratio Preserving Resize to Inner Box (`24x24`)**:
   - Crop tightly around black ink (`pixel < 128`) — raising `BlankCanvasError` if empty — pad into a centered square with pure white (`255`), and resize to `24x24` using `cv2.INTER_AREA`.
5. **Stroke-Thickness Normalization (`24x24`)**:
   - Measure `ink_ratio = count(pixel < 128) / (24 * 24)`:
     - If `ink_ratio > 0.34` (thick brush strokes that risk closing loops in `\alpha`, `\theta`, `8`, `\infty`), thin black ink with 1 iteration of `cv2.dilate(..., 2x2)` on the white background.
     - If `ink_ratio < 0.08` (very thin pen strokes or dots in `\div`, `\equiv`), thicken black ink with 1 iteration of `cv2.erode(..., 2x2)`.
6. **Center-of-Mass Alignment (`32x32`)**:
   - Place the `24x24` patch at `[4:28, 4:28]` on a `32x32` pure white (`255`) frame.
   - Compute ink center of mass `(cx, cy)` via `cv2.moments(255 - frame)`.
   - Shift via `cv2.warpAffine(..., borderValue=255)` so `(cx, cy)` aligns with `(15.5, 15.5)`, clamping `(dx, dy)` to the ink bounding box so zero ink pixels are clipped at the edges. Normalize to `[0.0, 1.0]`.

---

## 3. Two-Stage Modeling Progression & Dual-Checkpoint Architecture

### 3.1 Baseline k-NN vs. Deep Convolutional SE-ResNet
| Modeling Stage | Input Representation & Augmentations | Spatial Invariance | Official Split Accuracy |
| :--- | :--- | :--- | :--- |
| **Stage 1: Baseline k-NN** | Flattened raw `32x32` grayscale pixels (`1024`-dim vector) | **None** — sensitive to small pixel shifts and stroke width | **Top-1 = [PASTE_KNN_TOP1]%**<br>**Top-3 = [PASTE_KNN_TOP3]%** |
| **Stage 2: `SymbolResNet` / `CosineSymbolResNet`** | `(1, 32, 32)` tensor with safe rotation/affine augmentations + 5-view TTA | **High** — translation-equivariant `3x3` convs, SE channel attention, residual skips | **Top-1 = [PASTE_RESNET_TOP1]%**<br>**Top-3 = [PASTE_RESNET_TOP3]%** |

### 3.2 Dual-Checkpoint Support (`SymbolResNet` & `CosineSymbolResNet`)
`load_model()` inspects `checkpoint["arch"]`:
- **`SymbolResNet`**: 4-stage SE-ResNet (`stem` `1→64`, `stage1` `64`, `stage2` `128`, `stage3` `256`, `stage4` `384`, `head` with `LayerNorm(6144) → Dropout(0.40) → Linear(6144, 512) → SiLU → Dropout(0.25) → Linear(512, 369)`).
- **`CosineSymbolResNet`**: Identical backbone with an L2-normalized `CosineLinear(512, 369, scale=24.0)` head (`24.0 * F.linear(normalize(x), normalize(W))`) for tighter angular class margins on rare symbols.

### 3.3 5-View Test-Time Augmentation (`predict_with_tta`)
Evaluates 5 views in one batched CPU pass and averages softmax probabilities:
1. Original `32x32` aligned tensor
2. `1 px` left/up shift (`dx=-1, dy=-1`, white-padded)
3. `1 px` right/down shift (`dx=+1, dy=+1`, white-padded)
4. Slight ink thicken (blended `2x2` min-pool)
5. Slight ink thin (blended `2x2` max-pool)

---

## 4. Evaluation & Look-Alike Ambiguity Analysis

### 4.1 HASYv2 Official Fold Evaluation
- **Metrics**: **Top-1 Accuracy** and **Top-3 Accuracy** across the official HASYv2 folds (`369` classes).
  - Baseline k-NN: Top-1 = `[PASTE_KNN_TOP1]%`, Top-3 = `[PASTE_KNN_TOP3]%`.
  - SE-ResNet + 5-view TTA: Top-1 = `[PASTE_RESNET_TOP1]%`, Top-3 = `[PASTE_RESNET_TOP3]%`.

### 4.2 Visually Identical & Look-Alike Symbol Pairs
In isolated `32x32` single-symbol recognition without surrounding equation context, several LaTeX classes are geometrically indistinguishable:
- **`0`, `o`, and `O`**: Share near-identical closed-loop geometry without adjacent baseline/x-height characters.
- **`\Sigma` vs. `\sum`**: Differ primarily in math-mode sizing and subscript/superscript limits, which disappear after bounding-box normalization.
- **`\Delta` vs. `\triangle`**: Share identical equilateral triangle stroke topology.

**Why Top-3 Candidates Resolve Look-Alike Ambiguity in the UI**:
A single Top-1 output forces an arbitrary tie-break (e.g., returning `O` instead of `0`, or `\Sigma` instead of `\sum`). Surfacing the **Top-3 predictions** with KaTeX previews, confidence percentages, and one-click Copy buttons ensures all visually equivalent LaTeX candidates appear immediately so the user can select the exact intended symbol.

---

## 5. Class & Component Diagram

```mermaid
classDiagram
    class SEBasicBlock {
        +Conv2d conv1, conv2
        +BatchNorm2d bn1, bn2
        +SiLU act
        +Sequential se, shortcut
        +forward(x: Tensor) Tensor
    }

    class SymbolResNet {
        +Sequential stem, stage1, stage2, stage3, stage4, head
        +forward(x: Tensor) Tensor
    }

    class CosineSymbolResNet {
        +Sequential stem, stage1, stage2, stage3, stage4, head
        +CosineLinear head_6 (scale=24.0)
        +forward(x: Tensor) Tensor
    }

    class ImagePreprocessor {
        +int target_size = 32
        +int inner_size = 24
        +preprocess(image_base64: str) Tensor
        -_decode_base64_image(image_base64: str) ndarray
        -_adaptive_binarize(gray_arr: ndarray) ndarray
        -_resize_to_inner_box(binary_arr: ndarray) ndarray
        -_normalize_stroke_thickness(patch_24: ndarray) ndarray
        -_center_of_mass_align(patch_24: ndarray) ndarray
    }

    class InferenceService {
        -nn.Module model
        -dict~int, str~ idx_to_latex
        -ImagePreprocessor preprocessor
        +predict(image_base64: str, top_k: int = 3) PredictionResult
    }

    class FastAPIApp {
        +InferenceService service
        +health() HealthResponse
        +predict(req: PredictRequest) PredictResponse
    }

    SymbolResNet *-- SEBasicBlock
    CosineSymbolResNet *-- SEBasicBlock
    FastAPIApp --> InferenceService
    InferenceService --> ImagePreprocessor
    InferenceService --> SymbolResNet
    InferenceService --> CosineSymbolResNet
```

---

## 6. End-to-End Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as HTML5 Canvas / Upload (frontend/index.html)
    participant API as FastAPI Backend (api/main.py)
    participant Prep as ImagePreprocessor (OpenCV)
    participant Model as SymbolResNet / CosineSymbolResNet + 5-View TTA

    User->>UI: Draws symbol or uploads PNG/JPEG/WEBP
    UI->>UI: Client validation (<= 5 MB, 16x16..4096x4096, format)
    UI->>API: POST /api/v1/predict { image, top_k: 3 }

    API->>Prep: preprocess(image_base64)
    Prep->>Prep: Server validation (<= 5 MB, PNG/JPEG/WEBP, 16x16..4096x4096)

    alt Invalid file size, format, or resolution
        Prep-->>API: raises ValueError
        API-->>UI: 400 Bad Request { detail: "..." }
        UI-->>User: Displays validation error banner
    else Valid image
        Prep->>Prep: GaussianBlur(3x3) + adaptiveThreshold(25, 12) + speck filter
        alt No black ink (< 128) detected
            Prep-->>API: raises BlankCanvasError
            API-->>UI: 200 OK { is_blank: true, predictions: [] }
            UI-->>User: Displays blank-canvas prompt
        else Symbol detected
            Prep->>Prep: Tight crop -> 24x24 INTER_AREA -> ink_ratio thickness norm
            Prep->>Prep: Place in 32x32 white frame + cv2.moments CoM warpAffine to (15.5, 15.5)
            Prep-->>API: tensor (1, 1, 32, 32) in [0.0, 1.0]

            API->>Model: predict_top_k(model, tensor, top_k=3) [5-view TTA]
            Model-->>API: Top-3 (latex, confidence_pct, class_idx)
            API-->>UI: 200 OK { is_blank: false, low_confidence, predictions[3], inference_time_ms }
            UI->>UI: Render Top-3 KaTeX cards + Copy buttons
            UI-->>User: Displays Top-3 LaTeX candidates
        end
    end
```

---

## 7. API Contract & Edge-Case Handling

### 7.1 `POST /api/v1/predict`
- **Request (`PredictRequest`)**: `{"image": "<base64 PNG/JPEG/WEBP>", "top_k": 3}`.
- **Response (`PredictResponse`, `200 OK`)**:
  ```json
  {
    "is_blank": false,
    "low_confidence": false,
    "message": null,
    "inference_time_ms": 58.4,
    "processed_preview": "data:image/png;base64,iVBORw0KGgo...",
    "predictions": [
      { "latex": "\\div", "confidence": 91.42, "class_idx": 139 },
      { "latex": "\\mp", "confidence": 2.15, "class_idx": 144 },
      { "latex": "\\doteq", "confidence": 1.08, "class_idx": 187 }
    ]
  }
  ```

### 7.2 Edge-Case Handling
1. **File Size (`> 5 MB`), Format, or Resolution (`< 16x16` or `> 4096x4096`)**: Returns `400 Bad Request` with an explicit diagnostic message.
2. **Blank Canvas / Empty Photo**: Returns `200 OK` with `is_blank: true` and `predictions: []`.
3. **Low-Confidence Predictions (`< 25.0%`)**: Flags `low_confidence: true` with guidance while still returning the Top-3 candidates.
