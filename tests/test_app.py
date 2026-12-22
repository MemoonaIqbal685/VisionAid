"""CI tests for the currency app. They run on every push before deployment."""
import json
import os
import sys

import numpy as np
from PIL import Image

APP = os.path.join(os.path.dirname(__file__), "..", "app")
sys.path.insert(0, APP)


def test_required_files_exist():
    for f in ["app.py", "currency_cnn.onnx", "currency_labels.json", "requirements.txt"]:
        assert os.path.exists(os.path.join(APP, f)), f"missing app/{f}"


def test_labels_are_the_seven_notes():
    meta = json.load(open(os.path.join(APP, "currency_labels.json")))
    assert sorted(meta["classes"], key=int) == ["10", "20", "50", "100", "500", "1000", "5000"]
    assert meta["img_size"] == 224


def test_model_output_shape():
    import app
    x = np.zeros((1, 3, app.SIZE, app.SIZE), dtype=np.float32)
    out = app.SESSION.run(None, {app.INPUT: x})[0]
    assert out.shape == (1, 7)


def test_classify_returns_valid_note():
    import app
    img = Image.fromarray(np.random.randint(0, 255, (300, 500, 3), dtype=np.uint8))
    note, conf = app.classify(img)
    assert note in app.CLASSES
    assert 0.0 <= conf <= 1.0


def test_messages():
    import app
    assert app.message("500", 0.95, "en") == "500 rupees"
    assert app.message("500", 0.95, "ur") == "پانچ سو روپے"
    assert app.message("500", 0.30, "en") == app.NOT_FOUND["en"]


def test_ui_builds():
    import pytest
    pytest.importorskip("gradio")
    import app
    assert app.build_ui() is not None
