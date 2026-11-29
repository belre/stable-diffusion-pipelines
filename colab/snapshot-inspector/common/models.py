"""Model initialization helpers for rtmlib Wholebody and WD14-Tagger (ONNX)."""

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download

DEFAULT_WD14_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"


def _register_windows_cuda_dlls() -> None:
    """Windows 環境で PyTorch / nvidia パッケージ同梱の CUDA・cuDNN DLL を onnxruntime-gpu から参照できるようにする。"""
    import os
    import sys
    from pathlib import Path

    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    candidate_dirs: list[Path] = []
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            candidate_dirs.append(torch_lib)
        site_packages = Path(torch.__file__).resolve().parent.parent
        nvidia_dir = site_packages / "nvidia"
        if nvidia_dir.is_dir():
            for bin_dir in nvidia_dir.glob("*/bin"):
                if bin_dir.is_dir():
                    candidate_dirs.append(bin_dir)
    except Exception:
        pass

    current_path = os.environ.get("PATH", "")
    added = []
    for d in candidate_dirs:
        d_str = str(d)
        try:
            os.add_dll_directory(d_str)
        except Exception:
            pass
        if d_str not in current_path:
            added.append(d_str)
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + current_path


def get_onnx_device_config() -> tuple[str, list[str]]:
    """Return (rtmlib_device, ort_providers) based on available ONNX Runtime providers."""
    _register_windows_cuda_dlls()

    # PyTorch 等と同梱の CUDA/cuDNN 共有ライブラリを onnxruntime-gpu へ明示的に読み込ませる
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as e:
            print(f"ℹ️ ort.preload_dlls() skipped: {e}")

    available = ort.get_available_providers()
    use_cuda = "CUDAExecutionProvider" in available
    rtmlib_device = "cuda" if use_cuda else "cpu"
    ort_providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_cuda
        else ["CPUExecutionProvider"]
    )
    return rtmlib_device, ort_providers


def init_wholebody(
    mode: str = "performance",
    to_openpose: bool = False,
    device: str | None = None,
):
    """Initialize rtmlib Wholebody (COCO WholeBody 133 keypoints) model."""
    from rtmlib import Wholebody

    if device is None:
        device, _ = get_onnx_device_config()
    return Wholebody(
        to_openpose=to_openpose,
        mode=mode,
        backend="onnxruntime",
        device=device,
    )


class WD14Tagger:
    """
    SmilingWolf 系 WD14-Tagger (ONNX) を onnxruntime で直接推論するラッパー。
    タグの連続値信頼度スコア（0.0〜1.0）を取得できる。
    """

    def __init__(
        self,
        repo_id: str = DEFAULT_WD14_REPO,
        providers: list[str] | None = None,
    ):
        self.repo_id = repo_id
        if providers is None:
            _, providers = get_onnx_device_config()
        self.providers = providers

        model_path = hf_hub_download(repo_id=repo_id, filename="model.onnx")
        tags_path = hf_hub_download(repo_id=repo_id, filename="selected_tags.csv")

        self.session = ort.InferenceSession(model_path, providers=self.providers)
        active_providers = self.session.get_providers()
        if "CUDAExecutionProvider" in self.providers and "CUDAExecutionProvider" not in active_providers:
            print(
                "⚠️ 警告: WD14Tagger が CPUExecutionProvider にフォールバックしました。"
                "CPU版 onnxruntime の混入または CUDA/cuDNN ロード失敗の可能性があります。"
            )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.output_name = self.session.get_outputs()[0].name
        # 入力形状 [batch, height, width, 3] から正方形リサイズ解像度（通常448）を自動取得
        self.target_size = int(self.input_meta.shape[1])

        tags_df = pd.read_csv(tags_path)
        self.tag_names = tags_df["name"].astype(str).tolist()
        self.tag_categories = tags_df["category"].astype(int).tolist()
        self.rating_indices = [i for i, c in enumerate(self.tag_categories) if c == 9]
        self.general_indices = [i for i, c in enumerate(self.tag_categories) if c == 0]
        self.character_indices = [i for i, c in enumerate(self.tag_categories) if c == 4]

        print(
            f"Loaded WD14Tagger: {repo_id} "
            f"(size={self.target_size}, tags={len(self.tag_names)}, providers={active_providers})"
        )

    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        WD14-Tagger v3 標準の前処理:
        白背景で正方形パディング -> target_size へリサイズ -> BGR float32 (NHWC)。
        """
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        elif img_bgr.shape[2] == 4:
            alpha = img_bgr[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img_bgr[:, :, :3].astype(np.float32)
            white = np.full_like(bgr, 255.0)
            img_bgr = (bgr * alpha + white * (1.0 - alpha)).astype(np.uint8)

        h, w = img_bgr.shape[:2]
        max_dim = max(h, w)
        pad_top = (max_dim - h) // 2
        pad_bottom = max_dim - h - pad_top
        pad_left = (max_dim - w) // 2
        pad_right = max_dim - w - pad_left

        padded = cv2.copyMakeBorder(
            img_bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

        interp = cv2.INTER_AREA if max_dim > self.target_size else cv2.INTER_CUBIC
        resized = cv2.resize(
            padded, (self.target_size, self.target_size), interpolation=interp
        )
        # SmilingWolf ONNX モデルは BGR 順・[0, 255] スケールの float32 を期待する
        tensor = resized.astype(np.float32)
        return np.expand_dims(tensor, axis=0)

    def predict(self, img_bgr: np.ndarray) -> dict:
        """
        画像を推論し、rating / general / character の全信頼度スコア辞書を返す。
        """
        tensor = self.preprocess(img_bgr)
        probs = self.session.run([self.output_name], {self.input_name: tensor})[0][0]

        return {
            "rating": {self.tag_names[i]: float(probs[i]) for i in self.rating_indices},
            "general": {
                self.tag_names[i]: float(probs[i]) for i in self.general_indices
            },
            "character": {
                self.tag_names[i]: float(probs[i]) for i in self.character_indices
            },
        }


DEFAULT_DINOV2_REPO = "facebook/dinov2-base"


class DINOv2Embedder:
    """Hugging Face DINOv2 で L2 正規化済みの画像特徴ベクトル（CLS トークン）を抽出する。"""

    def __init__(self, model_id: str = DEFAULT_DINOV2_REPO, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._torch = torch
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        print(f"Loaded DINOv2Embedder: {model_id} on {self.device}")

    def _to_pil(self, img_bgr: np.ndarray):
        from PIL import Image

        if isinstance(img_bgr, Image.Image):
            return img_bgr.convert("RGB")

        if img_bgr.ndim == 2:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
        elif img_bgr.shape[2] == 4:
            alpha = img_bgr[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img_bgr[:, :, :3].astype(np.float32)
            composited = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
            img_rgb = cv2.cvtColor(composited, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)

    def embed(self, img_bgr: np.ndarray) -> np.ndarray:
        pil_img = self._to_pil(img_bgr)
        with self._torch.no_grad():
            inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :].float()
            cls_emb = self._torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
        return cls_emb.squeeze(0).cpu().numpy()

    def embed_spatial(self, img_bgr: np.ndarray) -> dict[str, np.ndarray]:
        """
        1 回の forward パスで以下の 3 本の L2 正規化済み特徴ベクトルを抽出する:
        - `cls`: CLS トークン (D,)
        - `lr_diff`: 左半分パッチ平均 - 右半分パッチ平均 (D,)  ※左右向きの識別に有効
        - `tb_diff`: 上半分パッチ平均 - 下半分パッチ平均 (D,)  ※仰角・画角の識別に有効
        """
        pil_img = self._to_pil(img_bgr)
        with self._torch.no_grad():
            inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            hs = outputs.last_hidden_state[0].float()  # (1 + R + P, D)

            cls_vec = self._torch.nn.functional.normalize(hs[0], p=2, dim=-1)

            n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
            patches = hs[1 + n_reg :]  # (P, D)
            n_patches = patches.shape[0]
            side = int(round(n_patches ** 0.5))
            if side * side == n_patches and side >= 2:
                grid = patches.view(side, side, -1)
                mid = side // 2
                left_mean = grid[:, :mid, :].mean(dim=(0, 1))
                right_mean = grid[:, side - mid :, :].mean(dim=(0, 1))
                top_mean = grid[:mid, :, :].mean(dim=(0, 1))
                bottom_mean = grid[side - mid :, :, :].mean(dim=(0, 1))
                lr_diff = self._torch.nn.functional.normalize(
                    left_mean - right_mean, p=2, dim=-1
                )
                tb_diff = self._torch.nn.functional.normalize(
                    top_mean - bottom_mean, p=2, dim=-1
                )
            else:
                lr_diff = self._torch.zeros_like(cls_vec)
                tb_diff = self._torch.zeros_like(cls_vec)

        return {
            "cls": cls_vec.cpu().numpy().astype(np.float32),
            "lr_diff": lr_diff.cpu().numpy().astype(np.float32),
            "tb_diff": tb_diff.cpu().numpy().astype(np.float32),
        }
