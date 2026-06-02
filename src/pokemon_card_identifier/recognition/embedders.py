from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


class BaseEmbedder:
    dim: int

    def encode_image(self, image_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def encode_path(self, path: str) -> np.ndarray:
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(path)
        return self.encode_image(image)


class ColorHashEmbedder(BaseEmbedder):
    """Small dependency-free fallback for smoke tests and demos.

    It is not meant to beat DINO/CLIP, but keeps the project runnable before ML
    dependencies and model weights are installed.
    """

    def __init__(self, bins: int = 8) -> None:
        self.bins = bins
        self.dim = bins * bins * bins + 64

    def encode_image(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (160, 224), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([small], [0, 1, 2], None, [self.bins] * 3, [0, 256, 0, 256, 0, 256])
        hist = hist.flatten().astype("float32")
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        phash = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype("float32")
        phash = (phash - phash.mean()).reshape(-1)
        vec = np.concatenate([hist, phash]).astype("float32")
        norm = np.linalg.norm(vec) + 1e-12
        return vec / norm


class TimmDinoEmbedder(BaseEmbedder):
    """DINOv2-style embedder through timm.

    The first run may download weights depending on the selected timm model.
    """

    def __init__(self, model_name: str = "vit_base_patch14_dinov2.lvd142m", device: str | None = None) -> None:
        try:
            import torch
            import timm
            from torchvision import transforms as T
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Install ML dependencies with: uv sync --extra ml") from exc

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0).to(self.device).eval()
        self.dim = int(getattr(self.model, "num_features", 768))
        self.transform = T.Compose(
            [
                T.Resize(518),
                T.CenterCrop(518),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def encode_image(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        with self.torch.inference_mode():
            x = self.transform(pil).unsqueeze(0).to(self.device)
            vec = self.model(x).detach().cpu().numpy().astype("float32")[0]
        norm = np.linalg.norm(vec) + 1e-12
        return vec / norm


@dataclass(slots=True)
class EmbedderFactory:
    name: str = "auto"

    def create(self) -> BaseEmbedder:
        if self.name in {"auto", "timm-dinov2", "dinov2"}:
            try:
                return TimmDinoEmbedder()
            except Exception:
                if self.name != "auto":
                    raise
                return ColorHashEmbedder()
        if self.name in {"colorhash", "classic"}:
            return ColorHashEmbedder()
        raise ValueError(f"Unknown embedder: {self.name}")
