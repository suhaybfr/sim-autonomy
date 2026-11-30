import os
import pytest
import config as C

W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "yolo_signs.pt")


@pytest.mark.skipif(not os.path.exists(W), reason="weights not present")
def test_class_names_match_model():
    from ultralytics import YOLO
    assert YOLO(W, task="detect").names == C.CLASS_NAMES


def test_units():
    assert C.ALPHA_SCALE * 30 == pytest.approx(0.25)
    assert (C.PIN_ENA, C.PIN_IN1, C.PIN_IN2, C.PIN_ENB, C.PIN_IN3, C.PIN_IN4) == (12, 17, 27, 13, 22, 23)
