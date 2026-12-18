"""Évaluation orientée déploiement d'un modèle BiStream : par signeur, calibration et abstention.

Usage :
    python scripts/evaluate_deployment.py --model-path runs/top250/bistream_v15_top250.pt \
        --data-dir data/processed --out-dir runs/top250

Trois questions auxquelles une moyenne globale ne répond pas :
1. Quelle exactitude pour la personne qui utilise le système (distribution par signeur) ?
2. La confiance affichée est-elle fiable (ECE, avant et après température apprise sur la validation) ?
3. Si le modèle peut répondre « je ne sais pas », quel taux de réponse pour quelle exactitude ?
"""

import argparse
import json
import sys
from pathlib import Path

import torch  # importé avant numpy/pandas : sinon c10.dll échoue sous Windows
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from lsfb_live.recognition.dataset import load_phonological_split_dataset
from lsfb_live.recognition.models import BiStreamMSSTClassifier, ModelArchitectureConfig

RAW_DIR = Path("data/raw/lsfb_isol")
SPLIT_FOLDS = {"val": (4,), "test": (0, 1)}
THRESHOLDS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TARGET_PRECISION = 0.90  # exactitude visée parmi les signes affichés en direct


def parse_cli_arguments() -> argparse.Namespace:
    """Analyse les arguments CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def split_signers(data_dir: Path, split_name: str) -> np.ndarray:
    """Identifiant du signeur de chaque séquence, dans l'ordre exact du préprocesseur."""
    mapping = json.loads((data_dir / "class_mapping.json").read_text(encoding="utf-8"))
    instances = pd.read_csv(RAW_DIR / "instances.csv")
    ids: set[str] = set()
    for fold in SPLIT_FOLDS[split_name]:
        ids.update(json.loads((RAW_DIR / "metadata" / "splits" / f"fold_{fold}.json").read_text(encoding="utf-8")))
    rows = instances[instances["sign"].isin(set(mapping["class_to_sign"])) & instances["id"].isin(ids)]
    labels = np.load(data_dir / f"{split_name}_labels.npy")
    if len(rows) != len(labels) or not (rows["sign"].map(mapping["sign_to_class"]).to_numpy() == labels).all():
        raise ValueError(f"Ordre des séquences '{split_name}' non reconstructible")
    return rows["signer"].to_numpy()


def collect_logits(model: torch.nn.Module, data_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Logits et étiquettes d'un split complet."""
    loader = DataLoader(load_phonological_split_dataset(data_dir, split_name), batch_size=256, shuffle=False)
    logits, labels = [], []
    model.eval()
    with torch.no_grad():
        for features, targets in loader:
            logits.append(model(features).numpy())
            labels.append(targets.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax numériquement stable."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Température minimisant la log-vraisemblance négative (grille fine, validation uniquement)."""
    grid = np.linspace(0.5, 4.0, 141)
    nll = [-np.log(softmax(logits, t)[np.arange(len(labels)), labels] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """ECE à intervalles égaux sur la confiance maximale."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs((pred[mask] == labels[mask]).mean() - conf[mask].mean())
    return float(ece)


def headline_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Top-1, Top-5 et exactitude équilibrée."""
    pred = probs.argmax(axis=1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    recalls = [(pred[labels == c] == c).mean() for c in np.unique(labels)]
    return {"top1": float((pred == labels).mean()), "top5": float((top5 == labels[:, None]).any(axis=1).mean()),
            "balanced": float(np.mean(recalls))}


def per_signer(probs: np.ndarray, labels: np.ndarray, signers: np.ndarray) -> pd.DataFrame:
    """Exactitude Top-1 par signeur, triée."""
    frame = pd.DataFrame({"signer": signers, "correct": probs.argmax(axis=1) == labels})
    return frame.groupby("signer")["correct"].agg(["mean", "size"]).rename(
        columns={"mean": "top1", "size": "n"}).sort_values("top1")


def selective_curve(probs: np.ndarray, labels: np.ndarray) -> list[dict[str, float]]:
    """Taux de réponse et exactitude parmi les réponses, pour chaque seuil de confiance."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == labels
    rows = []
    for threshold in THRESHOLDS:
        kept = conf >= threshold
        rows.append({"threshold": threshold, "coverage": float(kept.mean()),
                     "accuracy": float(correct[kept].mean()) if kept.any() else float("nan")})
    return rows


def recommended_threshold(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
    """Plus petit seuil dont l'exactitude parmi les réponses atteint TARGET_PRECISION sur la validation."""
    conf, correct = val_probs.max(axis=1), val_probs.argmax(axis=1) == val_labels
    for threshold in np.round(np.arange(0.20, 0.96, 0.01), 2):
        kept = conf >= threshold
        if kept.sum() >= 50 and correct[kept].mean() >= TARGET_PRECISION:
            return float(threshold)
    return 0.95


def main() -> int:
    """Calcule toutes les mesures et écrit deployment_eval.json et per_signer.csv."""
    args = parse_cli_arguments()
    mapping = json.loads((args.data_dir / "class_mapping.json").read_text(encoding="utf-8"))
    num_classes = len(mapping["class_to_sign"])
    model = BiStreamMSSTClassifier(ModelArchitectureConfig(input_dim=416, hidden_dim=192, num_classes=num_classes))
    model.load_state_dict(torch.load(args.model_path, weights_only=True))

    val_logits, val_labels = collect_logits(model, args.data_dir, "val")
    test_logits, test_labels = collect_logits(model, args.data_dir, "test")
    temperature = fit_temperature(val_logits, val_labels)
    raw_probs, cal_probs = softmax(test_logits), softmax(test_logits, temperature)
    threshold = recommended_threshold(softmax(val_logits, temperature), val_labels)
    conf = cal_probs.max(axis=1)
    kept = conf >= threshold
    operating_point = {"threshold": threshold, "chosen_on": "validation", "target_precision": TARGET_PRECISION,
                       "test_coverage": float(kept.mean()),
                       "test_accuracy": float((cal_probs.argmax(axis=1) == test_labels)[kept].mean())}

    signers = per_signer(cal_probs, test_labels, split_signers(args.data_dir, "test"))
    pred = cal_probs.argmax(axis=1)
    recalls = pd.Series({mapping["class_to_sign"][c]: float((pred[test_labels == c] == c).mean())
                         for c in np.unique(test_labels)}).sort_values()
    confusions = pd.Series(list(zip(test_labels[pred != test_labels], pred[pred != test_labels]))).value_counts().head(10)

    report = {
        "model": str(args.model_path), "classes": num_classes, "test_sequences": int(len(test_labels)),
        "test_signers": int(len(signers)), "headline": headline_metrics(cal_probs, test_labels),
        "chance_top1": 1 / num_classes,
        "calibration": {"temperature_fitted_on_val": temperature,
                        "ece_raw": expected_calibration_error(raw_probs, test_labels),
                        "ece_calibrated": expected_calibration_error(cal_probs, test_labels)},
        "per_signer_top1": {"min": float(signers["top1"].min()), "p10": float(signers["top1"].quantile(0.1)),
                            "median": float(signers["top1"].median()), "max": float(signers["top1"].max()),
                            "worst_signer": signers.index[0], "best_signer": signers.index[-1]},
        "selective_prediction": selective_curve(cal_probs, test_labels),
        "operating_point": operating_point,
        "hardest_signs": recalls.head(10).round(3).to_dict(),
        "easiest_signs": recalls.tail(10).round(3).to_dict(),
        "top_confusions": [{"true": mapping["class_to_sign"][int(t)], "predicted": mapping["class_to_sign"][int(p)],
                            "count": int(n)} for (t, p), n in confusions.items()],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "deployment_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    signers.to_csv(args.out_dir / "per_signer.csv")
    calibration_path = args.model_path.with_suffix(".calibration.json")
    calibration_path.write_text(json.dumps({"temperature": temperature, "recommended_threshold": threshold,
                                            "source": "scripts/evaluate_deployment.py, split de validation"},
                                           indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(args.out_dir / "test_logits.npz", logits=test_logits, labels=test_labels)
    print(json.dumps({k: report[k] for k in ("headline", "calibration", "per_signer_top1", "operating_point")}, indent=2))
    for row in report["selective_prediction"]:
        print(f"  seuil {row['threshold']:.1f} : répond à {row['coverage']:.1%}, exact à {row['accuracy']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
