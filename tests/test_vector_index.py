from __future__ import annotations

import numpy as np

from pokemon_card_identifier.recognition.vector_index import NumpyIndex


def test_numpy_index_search():
    vectors = np.eye(3, dtype="float32")
    index = NumpyIndex(vectors)
    scores, ids = index.search(np.array([0, 1, 0], dtype="float32"), top_k=2)
    assert ids[0, 0] == 1
    assert scores[0, 0] == 1.0
