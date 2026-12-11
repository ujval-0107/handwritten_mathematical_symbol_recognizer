import base64
import binascii
import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 4096
ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}


class BlankCanvasError(ValueError):
    """Raised when no ink pixels are detected after preprocessing."""


class ImagePreprocessor:
    """Converts base64 canvas/photo images into HASYv2-compatible (1, 1, 32, 32) tensors."""

    def __init__(
        self,
        target_size: int = 32,
        inner_size: int = 24,
        max_working_side: int = 256,
        ink_threshold: int = 128,
        border_margin_px: int = 2,
        min_component_area: int = 12,
    ) -> None:
        self.target_size = target_size
        self.inner_size = inner_size
        self.max_working_side = max_working_side
        self.ink_threshold = ink_threshold
        self.border_margin_px = border_margin_px
        self.min_component_area = min_component_area

    def _decode_base64_image(self, image_base64: str) -> np.ndarray:
        if not image_base64 or not isinstance(image_base64, str):
            raise ValueError("Image payload must be a non-empty base64 string.")

        encoded = image_base64.strip()
        if "," in encoded and encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1]

        if len(encoded) > (MAX_FILE_SIZE_BYTES * 4 // 3) + 1024:
            raise ValueError("Image file size exceeds the 5 MB limit.")

        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid base64 image encoding.") from exc

        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            size_mb = len(raw_bytes) / (1024 * 1024)
            raise ValueError(
                f"Image file size ({size_mb:.2f} MB) exceeds the 5 MB limit."
            )

        try:
            img = Image.open(io.BytesIO(raw_bytes))
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{img_format or 'unknown'}'. "
                    "Allowed formats: PNG, JPEG, WEBP."
                )

            width, height = img.size
            if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                raise ValueError(
                    f"Image resolution ({width}x{height}) is too small. "
                    f"Minimum allowed size is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} pixels."
                )
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
                raise ValueError(
                    f"Image resolution ({width}x{height}) exceeds the maximum allowed "
                    f"{MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} pixels."
                )

            img.load()
            img = ImageOps.exif_transpose(img)
        except ValueError:
            raise
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                "Unable to decode image bytes as a valid PNG, JPEG, or WEBP image."
            ) from exc

        # Composite transparent images onto pure white so transparent pixels do not become ink.
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(white_bg, rgba).convert("L")
        else:
            img = img.convert("L")

        return np.asarray(img, dtype=np.uint8)

    def _normalize_scale(self, gray_arr: np.ndarray) -> np.ndarray:
        """Downscale large camera photos so thresholding and border removal stay scale-invariant."""
        h, w = gray_arr.shape
        longest = max(h, w)
        if longest <= self.max_working_side:
            return gray_arr

        scale = self.max_working_side / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(gray_arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _binarize_and_isolate_interior(self, gray_arr: np.ndarray) -> np.ndarray:
        """Apply Otsu + Adaptive(31, 28) binarization and drop border-touching/tiny artifacts."""
        if float(np.median(gray_arr)) < 127.0:
            gray_arr = 255 - gray_arr

        if int(gray_arr.max()) - int(gray_arr.min()) < 20:
            raise BlankCanvasError("Canvas appears blank. No ink detected.")

        blurred = cv2.GaussianBlur(gray_arr, (3, 3), 0)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            28,
        )
        # Require both Otsu (global darkness) and Adaptive(31, 28) (local stroke contrast)
        # so uneven paper shadows and light gray paper stay pure white (255).
        binary = cv2.bitwise_or(otsu, adaptive)

        # Preserve solid dark stroke centers on light paper so thick brush strokes do not hollow out.
        if float(np.median(gray_arr)) > 150.0:
            binary = np.where(blurred < 80, 0, binary).astype(np.uint8)

        return self._remove_border_and_specks(binary)

    def _remove_border_and_specks(self, binary_arr: np.ndarray) -> np.ndarray:
        """Discard components touching the outer 2px border or smaller than min_component_area."""
        img_h, img_w = binary_arr.shape
        inv_mask = (255 - binary_arr > 127).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv_mask, connectivity=8)
        if num_labels <= 1:
            raise BlankCanvasError("Canvas appears blank. No ink detected.")

        margin = self.border_margin_px
        filtered = np.full_like(binary_arr, 255)
        kept = 0
        for label_idx in range(1, num_labels):
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            cw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[label_idx, cv2.CC_STAT_AREA])

            touches_border = (
                x < margin
                or y < margin
                or (x + cw) > (img_w - margin)
                or (y + ch) > (img_h - margin)
            )
            if touches_border or area < self.min_component_area:
                continue

            filtered[labels == label_idx] = 0
            kept += 1

        if kept == 0:
            raise BlankCanvasError("Canvas appears blank. No interior ink detected.")

        return filtered

    def _resize_to_inner_box(self, binary_arr: np.ndarray) -> np.ndarray:
        """Tightly crop around valid interior black ink, square-pad, and resize to 24x24."""
        ink_mask = binary_arr < self.ink_threshold
        ys, xs = np.where(ink_mask)
        if ys.size == 0 or xs.size == 0:
            raise BlankCanvasError("Canvas appears blank. No ink detected.")

        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        cropped = binary_arr[y_min : y_max + 1, x_min : x_max + 1]

        crop_h, crop_w = cropped.shape
        side = max(crop_h, crop_w)
        square = np.full((side, side), 255, dtype=np.uint8)
        y_offset = (side - crop_h) // 2
        x_offset = (side - crop_w) // 2
        square[y_offset : y_offset + crop_h, x_offset : x_offset + crop_w] = cropped

        patch_24 = cv2.resize(
            square,
            (self.inner_size, self.inner_size),
            interpolation=cv2.INTER_AREA,
        )
        pmin = int(patch_24.min())
        if 0 < pmin < 245:
            patch_24 = np.clip(
                ((patch_24.astype(np.float32) - pmin) / (255.0 - pmin)) * 255.0,
                0,
                255,
            ).astype(np.uint8)
        return patch_24

    def _normalize_stroke_thickness(self, patch_24: np.ndarray) -> np.ndarray:
        """Normalize stroke thickness on the 24x24 patch using ink_ratio thresholds."""
        ink_ratio = float(np.count_nonzero(patch_24 < self.ink_threshold)) / float(
            self.inner_size * self.inner_size
        )
        kernel = np.ones((2, 2), np.uint8)
        if ink_ratio > 0.34:
            return cv2.dilate(patch_24, kernel, iterations=1)
        if ink_ratio < 0.08:
            return cv2.erode(patch_24, kernel, iterations=1)
        return patch_24

    def _center_of_mass_align(self, patch_24: np.ndarray) -> np.ndarray:
        """Place 24x24 patch on a 32x32 white frame and shift CoM to (15.5, 15.5) without clipping."""
        frame = np.full((self.target_size, self.target_size), 255, dtype=np.uint8)
        margin = (self.target_size - self.inner_size) // 2
        frame[margin : margin + self.inner_size, margin : margin + self.inner_size] = patch_24

        inv = (255 - frame).astype(np.float32)
        moments = cv2.moments(inv)
        if moments["m00"] <= 0.0:
            raise BlankCanvasError("Canvas appears blank. No ink detected.")

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        ink_ys, ink_xs = np.where(frame < self.ink_threshold)
        if ink_ys.size == 0 or ink_xs.size == 0:
            return frame

        target_center = (self.target_size - 1) / 2.0
        desired_dx = target_center - cx
        desired_dy = target_center - cy

        min_dx = -float(ink_xs.min())
        max_dx = float((self.target_size - 1) - ink_xs.max())
        min_dy = -float(ink_ys.min())
        max_dy = float((self.target_size - 1) - ink_ys.max())

        dx = float(np.clip(desired_dx, min_dx, max_dx))
        dy = float(np.clip(desired_dy, min_dy, max_dy))

        transform = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        return cv2.warpAffine(
            frame,
            transform,
            (self.target_size, self.target_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    @staticmethod
    def _encode_preview_png(aligned_32: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", aligned_32)
        if not ok:
            raise ValueError("Failed to encode 32x32 model preview PNG.")
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def preprocess(self, image_base64: str) -> Tuple[torch.Tensor, str]:
        """Preprocess base64 image into ((1, 1, 32, 32) tensor in [0, 1], preview PNG data URI).

        Raises:
            BlankCanvasError: If no valid interior ink pixels remain after filtering.
            ValueError: If file size, format, or resolution validation fails.
        """
        gray_arr = self._decode_base64_image(image_base64)
        scaled = self._normalize_scale(gray_arr)
        binary = self._binarize_and_isolate_interior(scaled)
        patch_24 = self._resize_to_inner_box(binary)
        normalized_patch = self._normalize_stroke_thickness(patch_24)
        aligned_32 = self._center_of_mass_align(normalized_patch)

        preview_data_uri = self._encode_preview_png(aligned_32)
        arr = aligned_32.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        return tensor, preview_data_uri
