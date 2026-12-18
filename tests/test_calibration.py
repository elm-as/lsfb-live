"""Tests de la calibration en température et du seuil de confiance recommandé."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from lsfb_live.recognition.live_engine import load_calibration

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_deployment.py"
spec = importlib.util.spec_from_file_location("evaluate_deployment", SCRIPT)
evaluate_deployment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_deployment)


def test_missing_calibration_keeps_raw_softmax(tmp_path: Path) -> None:
    assert load_calibration(tmp_path / "model.pt") == {"temperature": 1.0}


def test_calibration_file_is_read_next_to_model(tmp_path: Path) -> None:
    (tmp_path / "model.calibration.json").write_text(json.dumps({"temperature": 0.7, "recommended_threshold": 0.6}))
    assert load_calibration(tmp_path / "model.pt")["temperature"] == 0.7


def test_fitted_temperature_recovers_known_scale() -> None:
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(4000, 10)) * 3
    labels = np.array([rng.choice(10, p=p) for p in evaluate_deployment.softmax(true_logits)])
    # Logits observés deux fois trop petits : la température optimale doit être proche de 0,5.
    assert abs(evaluate_deployment.fit_temperature(true_logits / 2, labels) - 0.5) < 0.05


def test_recommended_threshold_reaches_target_precision() -> None:
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.2, 1.0, 5000)
    labels = np.zeros(5000, dtype=int)
    correct = rng.uniform(size=5000) < conf  # exactitude égale à la confiance : modèle bien calibré
    probs = np.column_stack([np.where(correct, conf, 1 - conf), np.where(correct, 1 - conf, conf)])
    threshold = evaluate_deployment.recommended_threshold(probs, labels)
    kept = probs.max(axis=1) >= threshold
    assert (probs.argmax(axis=1) == labels)[kept].mean() >= evaluate_deployment.TARGET_PRECISION
