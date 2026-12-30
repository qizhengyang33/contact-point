import numpy as np
import pytest

from tennis_contact.ball import (
    BALL,
    RACKET,
    Detection,
    balls_near,
    crop_square,
    decode,
    pick_ball,
)

WRIST, TORSO = np.array([100.0, 100.0]), 50.0


def ball(x: float, y: float, score: float, class_id: int = BALL) -> Detection:
    return Detection(x, y, 7, 7, score, class_id)


def test_pick_ball_takes_the_most_confident_one_beside_the_wrist() -> None:
    racket = ball(140, 100, 0.95, RACKET)
    printed_on_shirt = ball(60, 100, 0.9)  # left of the wrist
    on_the_court = ball(180, 100, 0.85)  # 1.6 torso lengths away
    hit, other = ball(150, 110, 0.8), ball(140, 90, 0.5)
    found = [racket, printed_on_shirt, on_the_court, hit, other]
    assert pick_ball(found, WRIST, TORSO) is hit
    assert pick_ball(found[:3], WRIST, TORSO) is None
    assert pick_ball([hit], WRIST, TORSO, min_score=0.9) is None
    assert balls_near(found, WRIST, TORSO) == [ball(60, 100, 0.9), hit, other]


def test_crop_is_centered_scaled_and_gray_outside_the_image() -> None:
    image = np.zeros((100, 100, 3), np.uint8)
    image[48:53, 8:13] = 255
    crop = crop_square(image, np.array([10.0, 50.0]), half=20, size=80)
    assert crop.shape == (80, 80, 3)
    assert crop[40, 40].tolist() == [255, 255, 255]
    assert crop[40, 5].tolist() == [114, 114, 114]  # left of the image border


def test_decode_places_a_box_on_its_grid_cell() -> None:
    size = 64  # grids of 8x8, 4x4 and 2x2 cells
    output = np.zeros((64 + 16 + 4, 7))
    cell = 64 + 1 * 4 + 2  # stride 16, row 1, column 2
    output[cell] = [0.5, 0.25, np.log(2), 0, 0.5, 0.8, 0.0]
    boxes, scores = decode(output, size)
    assert boxes[cell] == pytest.approx([40, 20, 32, 16])
    assert scores[cell] == pytest.approx([0.4, 0.0])
