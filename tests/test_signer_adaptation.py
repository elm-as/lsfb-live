"""Tests du protocole d'adaptation au signeur (inscription, prototypes, tête réajustée)."""

import importlib.util
from pathlib import Path

import numpy as np
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_signer_adaptation.py"
spec = importlib.util.spec_from_file_location("evaluate_signer_adaptation", SCRIPT)
adaptation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adaptation)


def test_enrollment_keeps_at_least_one_sequence_per_enrolled_sign() -> None:
    labels = np.array([0, 0, 0, 1, 1, 2])
    enroll, rest = adaptation.enrollment_split(labels, 1, np.random.default_rng(0))
    assert set(labels[enroll]) == {0, 1}          # le signe 2 n'a qu'un exemple : pas d'inscription
    assert set(enroll).isdisjoint(rest) and len(enroll) + len(rest) == len(labels)


def test_prototypes_fix_a_signer_specific_confusion() -> None:
    rng = np.random.default_rng(0)
    centres = np.eye(4)[:2] * 5                    # le signeur produit les signes 0 et 1 autour de ces points
    emb = np.vstack([centres[c] + rng.normal(0, 0.3, 4) for c in (0, 1) * 20])
    labels = np.array([0, 1] * 20)
    base = np.tile([0.0, 1.0], (len(labels), 1))  # le modèle de base répond toujours 1
    scores = adaptation.prototype_scores(emb, base, (emb[:4], labels[:4]), alpha=4.0)
    assert (scores.argmax(1) == labels).mean() > 0.95


def test_head_with_zero_step_equals_base_model() -> None:
    head = torch.nn.Linear(4, 3)
    emb = np.random.default_rng(1).normal(size=(10, 4)).astype(np.float32)
    enroll = (emb[:3], np.array([0, 1, 2]))
    with torch.no_grad():
        expected = head(torch.from_numpy(emb)).numpy()
    assert np.allclose(adaptation.finetuned_head_scores(head, emb, enroll, 0.0), expected, atol=1e-6)
