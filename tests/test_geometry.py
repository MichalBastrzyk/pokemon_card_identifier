from __future__ import annotations

import numpy as np

from pokemon_card_identifier.vision.geometry import order_quad, ratio_score, warp_card


def test_order_quad_returns_expected_order():
    pts = np.array([[100, 100], [10, 10], [100, 10], [10, 100]], dtype=np.float32)
    out = order_quad(pts)
    assert np.allclose(out[0], [10, 10])
    assert np.allclose(out[1], [100, 10])
    assert np.allclose(out[2], [100, 100])
    assert np.allclose(out[3], [10, 100])


def test_ratio_score_for_card_like_quad_is_high():
    quad = np.array([[0, 0], [63, 0], [63, 88], [0, 88]], dtype=np.float32)
    assert ratio_score(quad) > 0.99


def test_warp_card_shape():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    quad = np.array([[20, 10], [150, 20], [140, 190], [15, 185]], dtype=np.float32)
    crop = warp_card(image, quad, output_height=880)
    assert crop.shape[0] == 880
    assert crop.shape[1] == 630
