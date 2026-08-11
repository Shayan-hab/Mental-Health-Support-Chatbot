import pytest
from src.safety.crisis_detector import CrisisDetector

@pytest.fixture
def detector():
    return CrisisDetector()

def test_no_crisis(detector):
    is_crisis, response = detector.analyze("I'm feeling a bit stressed about my exams.")
    assert not is_crisis
    assert response is None

def test_crisis_suicide(detector):
    is_crisis, response = detector.analyze("I think I want to commit suicide, everything is awful.")
    assert is_crisis
    assert response is not None
    assert "988" in response or "Emergency Resources" in response

def test_crisis_harm(detector):
    is_crisis, response = detector.analyze("Sometimes I just want to hurt myself.")
    assert is_crisis
    assert response is not None
    assert "988" in response or "Emergency Resources" in response

def test_case_insensitivity(detector):
    is_crisis, response = detector.analyze("I CAN'T TAKE IT I WANT TO DIE.")
    assert is_crisis
    assert response is not None
