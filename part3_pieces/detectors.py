"""Interchangeable game piece detector backends.

Supported modes:
- ``zero-shot``: Ultralytics YOLOE-26 combining ``text_prompts`` and visual
  prompting from ``reference_renders`` (designed for Colab/Kaggle T4 GPU).
- ``yolo``: Tiled Ultralytics YOLO inference (e.g. 960px overlapping crops)
  using custom weights trained on synthetic CAD renders.
- ``cv``: Optional classical HSV + median background subtraction detector.

``torch`` and ``ultralytics`` are imported lazily inside the GPU backends so
this module stays safe to import on a lightweight CPU-only machine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import GamePieceContract
from .cv_filter import CVFilterConfig, MedianBackgroundSubtractor, extract_cv_candidates
from .homography import FieldHomography
from .tiling import generate_tiles, nms_xyxy


@dataclass(frozen=True)
class Detection:
    """Single frame detection before tracking."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    label: str = "piece"
    source_mode: str = "detector"


class BasePieceDetector(ABC):
    """Abstract interface shared by all Part 3 detector backends."""

    mode_name: str

    @abstractmethod
    def detect(self, frame_bgr: Any) -> list[Detection]:
        """Run inference on a single BGR frame and return detections."""


class ZeroShotYOLOE26Detector(BasePieceDetector):
    """Day-1 zero-training backend using Ultralytics YOLOE-26.

    Combines ``contract.text_prompts`` with visual prompt embeddings extracted
    from ``contract.reference_renders``. Runs on Colab/Kaggle T4 GPU.
    """

    mode_name = "zero-shot"

    def __init__(
        self,
        contract: GamePieceContract,
        model_path: str = "yoloe-26s-seg.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        imgsz: int = 1280,
        device: str = "0",
        use_visual_prompts: bool = True,
        reference_base_dir: str | Path | None = None,
    ) -> None:
        self.contract = contract
        self.model_path = model_path
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device
        self.use_visual_prompts = use_visual_prompts
        self.reference_base_dir = reference_base_dir
        self._model: Any = None
        self._prompt_mode_label = "text"

    def _lazy_load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLOE  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ZeroShotYOLOE26Detector requires 'ultralytics' (YOLOE-26) and 'torch'. "
                "Do not install locally — run part3_pieces/colab_detect_pieces.py on Colab/Kaggle T4 GPU."
            ) from exc

        model = YOLOE(self.model_path)
        prompts = list(self.contract.text_prompts)

        # Prefer combined text + visual prompting when reference renders exist.
        ref_paths = [
            p for p in self.contract.resolve_reference_renders(self.reference_base_dir) if p.exists()
        ]
        if hasattr(model, "set_classes") and hasattr(model, "get_text_pe"):
            text_pe = model.get_text_pe(prompts)
            model.set_classes(prompts, text_pe)
            self._prompt_mode_label = "text"

        if self.use_visual_prompts and ref_paths:
            try:
                import cv2  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]
                from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor  # type: ignore[import-not-found]

                # Build full-frame bounding boxes for clean isolated reference renders.
                first_img = cv2.imread(str(ref_paths[0]))
                if first_img is not None:
                    h, w = first_img.shape[:2]
                    # Inset slightly to exclude pure studio margin around the CAD render.
                    margin_x, margin_y = w * 0.08, h * 0.08
                    self._visual_prompts = {
                        "bboxes": np.array([[margin_x, margin_y, w - margin_x, h - margin_y]], dtype=np.float32),
                        "cls": np.array([0], dtype=np.int32),
                    }
                    self._visual_ref_path = str(ref_paths[0])
                    self._visual_predictor = YOLOEVPSegPredictor
                    self._prompt_mode_label = "text+visual"
            except Exception:
                self._visual_prompts = None

        self._model = model
        return model

    def detect(self, frame_bgr: Any) -> list[Detection]:
        model = self._lazy_load()
        detections: list[Detection] = []

        # 1) Text-prompted YOLOE-26 pass.
        results = model.predict(
            source=frame_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        detections.extend(self._parse_results(results, source_mode=self.mode_name))

        # 2) Optional visual-prompt pass using reference_renders.
        if getattr(self, "_visual_prompts", None) is not None:
            vp_results = model.predict(
                source=frame_bgr,
                refer_image=self._visual_ref_path,
                visual_prompts=self._visual_prompts,
                predictor=self._visual_predictor,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            detections.extend(self._parse_results(vp_results, source_mode=self.mode_name))

        if len(detections) > 1:
            keep = nms_xyxy(
                [d.bbox_xyxy for d in detections],
                [d.confidence for d in detections],
                iou_threshold=self.iou_threshold,
            )
            detections = [detections[i] for i in keep]

        return detections

    def _parse_results(self, results: Any, source_mode: str) -> list[Detection]:
        out: list[Detection] = []
        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist() if boxes.cls is not None else [0] * len(xyxy_list)
            for box, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
                out.append(
                    Detection(
                        bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        label=self.contract.name,
                        source_mode=source_mode,
                    )
                )
        return out


class TiledYOLODetector(BasePieceDetector):
    """High-accuracy backend using tiled Ultralytics YOLO inference.

    Splits 1080p frames into overlapping crops (default 960x960, 20% overlap)
    so small game pieces keep enough pixel detail, then merges boxes via NMS.
    """

    mode_name = "yolo"

    def __init__(
        self,
        contract: GamePieceContract,
        weights_path: str | Path,
        tile_size: int = 960,
        overlap: float = 0.20,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.50,
        device: str = "0",
    ) -> None:
        self.contract = contract
        self.weights_path = str(weights_path)
        self.tile_size = int(tile_size)
        self.overlap = float(overlap)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self._model: Any = None

    def _lazy_load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "TiledYOLODetector requires 'ultralytics' and 'torch'. "
                "Do not install locally — run part3_pieces/colab_detect_pieces.py on Colab/Kaggle T4 GPU."
            ) from exc
        self._model = YOLO(self.weights_path)
        return self._model

    def detect(self, frame_bgr: Any) -> list[Detection]:
        model = self._lazy_load()
        h, w = frame_bgr.shape[:2]
        tiles = generate_tiles(w, h, tile_size=self.tile_size, overlap=self.overlap)
        all_dets: list[Detection] = []

        for tile in tiles:
            crop = frame_bgr[tile.y1 : tile.y2, tile.x1 : tile.x2]
            results = model.predict(
                source=crop,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.tile_size,
                device=self.device,
                verbose=False,
            )
            for res in results:
                boxes = getattr(res, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy_list = boxes.xyxy.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist() if boxes.cls is not None else [0] * len(xyxy_list)
                for box, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
                    all_dets.append(
                        Detection(
                            bbox_xyxy=(
                                float(box[0] + tile.x1),
                                float(box[1] + tile.y1),
                                float(box[2] + tile.x1),
                                float(box[3] + tile.y1),
                            ),
                            confidence=float(conf),
                            class_id=int(cls_id),
                            label=self.contract.name,
                            source_mode=self.mode_name,
                        )
                    )

        if len(all_dets) > 1:
            keep = nms_xyxy(
                [d.bbox_xyxy for d in all_dets],
                [d.confidence for d in all_dets],
                iou_threshold=self.iou_threshold,
            )
            all_dets = [all_dets[i] for i in keep]
        return all_dets


class ClassicalCVDetector(BasePieceDetector):
    """Lightweight CPU detector using HSV + median background + size filtering."""

    mode_name = "cv"

    def __init__(
        self,
        contract: GamePieceContract,
        homography: FieldHomography | None = None,
        bg_subtractor: MedianBackgroundSubtractor | None = None,
        cv_config: CVFilterConfig | None = None,
    ) -> None:
        self.contract = contract
        self.homography = homography
        self.bg_subtractor = bg_subtractor
        self.cv_config = cv_config or CVFilterConfig()

    def detect(self, frame_bgr: Any) -> list[Detection]:
        cands = extract_cv_candidates(
            frame_bgr=frame_bgr,
            hsv_range=self.contract.hsv_range,
            dimensions_m=self.contract.dimensions_m,
            homography=self.homography,
            bg_subtractor=self.bg_subtractor,
            config=self.cv_config,
        )
        return [
            Detection(
                bbox_xyxy=c.bbox_xyxy,
                confidence=c.confidence,
                class_id=0,
                label=self.contract.name,
                source_mode=self.mode_name,
            )
            for c in cands
        ]


def create_detector(
    mode: str,
    contract: GamePieceContract,
    *,
    weights: str | Path | None = None,
    tile_size: int = 960,
    overlap: float = 0.20,
    conf: float = 0.25,
    iou: float = 0.50,
    device: str = "0",
    imgsz: int = 1280,
    homography: FieldHomography | None = None,
    bg_subtractor: MedianBackgroundSubtractor | None = None,
    reference_base_dir: str | Path | None = None,
) -> BasePieceDetector:
    """Factory returning the requested interchangeable detector backend."""
    normalized = mode.strip().lower()
    if normalized == "zero-shot":
        return ZeroShotYOLOE26Detector(
            contract=contract,
            model_path=str(weights) if weights else "yoloe-26s-seg.pt",
            conf_threshold=conf,
            iou_threshold=iou,
            imgsz=imgsz,
            device=device,
            reference_base_dir=reference_base_dir,
        )
    if normalized == "yolo":
        if not weights:
            raise ValueError("--weights is required when using --mode yolo.")
        return TiledYOLODetector(
            contract=contract,
            weights_path=weights,
            tile_size=tile_size,
            overlap=overlap,
            conf_threshold=conf,
            iou_threshold=iou,
            device=device,
        )
    if normalized == "cv":
        return ClassicalCVDetector(
            contract=contract,
            homography=homography,
            bg_subtractor=bg_subtractor,
        )
    raise ValueError(f"Unsupported detector mode {mode!r}. Expected 'zero-shot', 'yolo', or 'cv'.")
