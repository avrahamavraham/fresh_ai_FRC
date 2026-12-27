"""Part 3: Pluggable FRC game piece detection and tracking."""

from .config import GamePieceContract, HsvRange, load_game_piece_config
from .cv_filter import (
    CVFilterConfig,
    MedianBackgroundSubtractor,
    cross_check_detections,
    extract_cv_candidates,
    filter_by_expected_size,
    hsv_in_range_pixel,
    hsv_mask,
    rgb_to_opencv_hsv,
)
from .detectors import (
    BasePieceDetector,
    ClassicalCVDetector,
    Detection,
    TiledYOLODetector,
    ZeroShotYOLOE26Detector,
    create_detector,
)
from .homography import FieldHomography
from .schema import (
    REQUIRED_FIELDS,
    PieceRecord,
    load_pieces_jsonl,
    validate_piece_record,
    write_pieces_jsonl,
)
from .tiling import Tile, compute_iou_xyxy, generate_tiles, nms_xyxy
from .tracker import ByteTrackAdapter, TrackState, VelocityKalmanTracker

__all__ = [
    "BasePieceDetector",
    "ByteTrackAdapter",
    "CVFilterConfig",
    "ClassicalCVDetector",
    "Detection",
    "FieldHomography",
    "GamePieceContract",
    "HsvRange",
    "MedianBackgroundSubtractor",
    "PieceRecord",
    "REQUIRED_FIELDS",
    "Tile",
    "TiledYOLODetector",
    "TrackState",
    "VelocityKalmanTracker",
    "ZeroShotYOLOE26Detector",
    "compute_iou_xyxy",
    "create_detector",
    "cross_check_detections",
    "extract_cv_candidates",
    "filter_by_expected_size",
    "generate_tiles",
    "hsv_in_range_pixel",
    "hsv_mask",
    "load_game_piece_config",
    "load_pieces_jsonl",
    "nms_xyxy",
    "rgb_to_opencv_hsv",
    "validate_piece_record",
    "write_pieces_jsonl",
]
