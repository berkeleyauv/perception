from pathlib import Path

import cv2
import numpy as np
from perception.tasks.slalom.classical import PassSide, SlalomDetector


TEST_DIR = Path(__file__).parent
TEST_OUTPUTS = TEST_DIR / "test_outputs"


def make_frame() -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 70, 65)

    cv2.rectangle(frame, (130, 110), (165, 430), (240, 240, 240), -1)
    cv2.rectangle(frame, (300, 90), (335, 430), (0, 0, 230), -1)
    cv2.rectangle(frame, (475, 130), (510, 430), (240, 240, 240), -1)
    return frame


def test_detects_pipe_triplet() -> None:
    detector = SlalomDetector()
    estimate = detector.detect(make_frame(), pass_side=PassSide.LEFT)

    assert estimate.valid
    assert estimate.red_pipe is not None
    assert estimate.left_white_pipe is not None
    assert estimate.right_white_pipe is not None
    assert estimate.confidence > 0.8


def test_left_pass_side_targets_left_corridor() -> None:
    detector = SlalomDetector()
    estimate = detector.detect(make_frame(), pass_side=PassSide.LEFT)

    assert estimate.target_x < estimate.red_pipe.center_x / 640
    assert 0.25 < estimate.target_x < 0.5


def test_right_pass_side_targets_right_corridor() -> None:
    detector = SlalomDetector()
    estimate = detector.detect(make_frame(), pass_side=PassSide.RIGHT)

    assert estimate.target_x > estimate.red_pipe.center_x / 640
    assert 0.5 < estimate.target_x < 0.75


def test_selects_nearest_white_red_white_set_by_apparent_size() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 70, 65)

    # Farther set: shorter poles near the top of the frame.
    cv2.rectangle(frame, (35, 70), (49, 220), (240, 240, 240), -1)
    cv2.rectangle(frame, (120, 65), (134, 215), (0, 0, 230), -1)
    cv2.rectangle(frame, (205, 75), (219, 225), (240, 240, 240), -1)
    # Nearest set: larger poles extending lower in the image.
    cv2.rectangle(frame, (350, 105), (364, 430), (240, 240, 240), -1)
    cv2.rectangle(frame, (425, 95), (439, 430), (0, 0, 230), -1)
    cv2.rectangle(frame, (520, 110), (534, 430), (240, 240, 240), -1)

    estimate = SlalomDetector().detect(frame)

    assert estimate.red_pipe is not None
    assert estimate.red_pipe.center_x > 400
    assert estimate.left_white_pipe is not None
    assert estimate.right_white_pipe is not None


def test_missing_white_pipe_uses_red_pipe_fallback() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 70, 65)
    cv2.rectangle(frame, (300, 90), (335, 430), (0, 0, 230), -1)

    detector = SlalomDetector()
    estimate = detector.detect(frame, pass_side=PassSide.LEFT)

    assert estimate.valid
    assert estimate.confidence < 0.5
    assert estimate.target_x < estimate.red_pipe.center_x / 640


def test_white_pole_mode_targets_left_of_pole() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 70, 65)
    cv2.rectangle(frame, (300, 90), (335, 430), (240, 240, 240), -1)

    detector = SlalomDetector()
    estimate = detector.detect_white_pole_target(frame, target_side=PassSide.LEFT)

    assert estimate.valid
    assert estimate.white_pipe is not None
    assert estimate.target_x < estimate.white_pipe.center_x / 640


def test_white_pole_mode_targets_right_of_pole() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 70, 65)
    cv2.rectangle(frame, (300, 90), (335, 430), (240, 240, 240), -1)

    detector = SlalomDetector()
    estimate = detector.detect_white_pole_target(frame, target_side=PassSide.RIGHT)

    assert estimate.valid
    assert estimate.white_pipe is not None
    assert estimate.target_x > estimate.white_pipe.center_x / 640


def test_white_pole_auto_side_targets_toward_image_center() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 70, 65)
    cv2.rectangle(frame, (120, 90), (155, 430), (240, 240, 240), -1)

    detector = SlalomDetector()
    estimate = detector.detect_white_pole_target(frame, target_side=None)

    assert estimate.valid
    assert estimate.white_pipe is not None
    assert estimate.target_side == PassSide.RIGHT
    assert estimate.target_x > estimate.white_pipe.center_x / 640


def test_white_pole_mode_targets_midpoint_when_dark_red_pair_is_visible() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (60, 120, 120)
    cv2.rectangle(frame, (170, 120), (185, 390), (245, 245, 245), -1)
    cv2.line(frame, (420, 90), (455, 410), (15, 25, 25), 12)

    detector = SlalomDetector()
    estimate = detector.detect_white_pole_target(
        frame, target_side=None, method="contrast"
    )

    assert estimate.valid
    assert estimate.white_pipe is not None
    assert estimate.red_pipe is not None

    expected_midpoint = (
        (estimate.white_pipe.center_x + estimate.red_pipe.center_x) / 2 / 640
    )
    assert abs(estimate.target_x - expected_midpoint) < 0.02


def test_channel33_contrast_outputs() -> None:
    """Save real-footage debug images under tests/test_outputs/ for inspection."""
    image_path = TEST_DIR.parents[3] / "course_footage" / "channel33.png"
    frame = cv2.imread(str(image_path))
    assert frame is not None, f"Could not read test image: {image_path}"

    detector = SlalomDetector()
    estimate = detector.detect(frame, pass_side=PassSide.LEFT, method="contrast")
    annotated = detector.annotate(frame, estimate)
    red_mask, white_mask = detector.segment_contrast(frame)

    if not estimate.valid:
        cv2.putText(
            annotated,
            "No pipes detected (contrast mode)",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    TEST_OUTPUTS.mkdir(exist_ok=True)
    outputs = {
        "channel33_contrast_annotated.png": annotated,
        "channel33_contrast_dark_mask.png": red_mask,
        "channel33_contrast_bright_mask.png": white_mask,
    }
    for filename, image in outputs.items():
        output_path = TEST_OUTPUTS / filename
        assert cv2.imwrite(str(output_path), image), f"Could not write {output_path}"


def test_channel5_detects_white_pole_and_saves_output() -> None:
    """Exercise the blue-water fallback and save its annotation for inspection."""
    image_path = TEST_DIR.parents[3] / "course_footage" / "channel5.png"
    frame = cv2.imread(str(image_path))
    assert frame is not None, f"Could not read test image: {image_path}"

    detector = SlalomDetector()
    estimate = detector.detect(frame, pass_side=PassSide.LEFT)
    white_pipe = estimate.left_white_pipe or estimate.right_white_pipe

    assert white_pipe is not None
    assert white_pipe.label == "white"
    assert 0.50 < white_pipe.center_x / frame.shape[1] < 0.70
    assert estimate.red_pipe is not None
    assert 0.08 < abs(estimate.red_pipe.center_x - white_pipe.center_x) / frame.shape[1] < 0.20

    annotated = detector.annotate(frame, estimate)
    search_region = detector._pair_search_region(frame.shape, white_pipe)
    roi_overlay = frame.copy()
    roi_overlay[search_region > 0] = (
        0.55 * roi_overlay[search_region > 0] + 0.45 * np.array([0, 255, 0])
    ).astype(np.uint8)
    roi_overlay = detector.annotate(roi_overlay, estimate)
    red_mask, white_mask = detector.segment(frame)
    contrast_estimate = detector.detect(
        frame, pass_side=PassSide.LEFT, method="contrast"
    )
    contrast_white_pipe = (
        contrast_estimate.left_white_pipe or contrast_estimate.right_white_pipe
    )
    assert contrast_white_pipe is not None
    contrast_annotated = detector.annotate(frame, contrast_estimate)
    contrast_red_mask, contrast_white_mask = detector.segment_contrast(frame)
    TEST_OUTPUTS.mkdir(exist_ok=True)
    outputs = {
        "channel5_hsv_annotated.png": annotated,
        "channel5_pair_search_region.png": roi_overlay,
        "channel5_hsv_red_mask.png": red_mask,
        "channel5_hsv_white_mask.png": white_mask,
        "channel5_contrast_annotated.png": contrast_annotated,
        "channel5_contrast_dark_mask.png": contrast_red_mask,
        "channel5_contrast_bright_mask.png": contrast_white_mask,
    }
    for filename, image in outputs.items():
        output_path = TEST_OUTPUTS / filename
        assert cv2.imwrite(str(output_path), image), f"Could not write {output_path}"
