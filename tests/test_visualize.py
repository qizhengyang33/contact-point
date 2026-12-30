import numpy as np

from tennis_contact.visualize import blur_face, crop_around, draw_pose


def test_draw_pose_changes_pixels_and_keeps_input() -> None:
    image = np.zeros((100, 100, 3), np.uint8)
    kpts = np.random.default_rng(0).uniform(10, 90, size=(17, 2))
    out = draw_pose(image, kpts, np.ones(17))
    assert out.any() and not image.any()


def test_draw_pose_with_missing_frame_returns_copy() -> None:
    image = np.zeros((50, 50, 3), np.uint8)
    out = draw_pose(image, np.full((17, 2), np.nan), np.zeros(17))
    assert not out.any()


def test_crop_around_returns_requested_size_even_at_border() -> None:
    image = np.zeros((200, 300, 3), np.uint8)
    assert crop_around(image, np.array([250, 150, 300, 200]), size=64).shape == (64, 64, 3)


def test_blur_face_changes_only_the_head() -> None:
    image = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
    keypoints = np.full((17, 2), 250.0)
    keypoints[:5] = (100.0, 80.0)
    out = blur_face(image, keypoints, torso=100.0)
    assert out[70:90, 90:110].std() < 0.3 * image[70:90, 90:110].std()
    assert np.array_equal(out[120:], image[120:]) and np.array_equal(out[:, 140:], image[:, 140:])
