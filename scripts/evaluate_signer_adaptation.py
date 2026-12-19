"""Adaptation au signeur : quelques exemples de l'utilisateur améliorent-ils la reconnaissance ?

Usage :
    python scripts/evaluate_signer_adaptation.py --model-path models/bistream_best.pt \
        --data-dir data/processed_core --out-dir docs/results/core30

Protocole (aucun réglage sur le test) :
- pour chaque signeur, k exemples par signe servent d'« inscription », le reste sert à l'évaluation ;
- le modèle de base est évalué sur exactement les mêmes séquences restantes ;
- deux méthodes, réglées sur les signeurs de validation puis appliquées telles quelles au test :
  * prototypes : score = logits + alpha * similarité cosinus aux moyennes des exemples du signeur ;
  * tête réajustée : quelques pas de descente sur la seule couche finale, rappel vers les poids d'origine ;
- 5 tirages des exemples d'inscription, résultats moyens.
"""

import torch  # importé avant numpy/pandas : sinon c10.dll échoue sous Windows
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lsfb_live.recognition.dataset import load_phonological_split_dataset
from lsfb_live.recognition.models import BiStreamMSSTClassifier, ModelArchitectureConfig

_spec = importlib.util.spec_from_file_location("evaluate_deployment", Path(__file__).with_name("evaluate_deployment.py"))
_deploy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_deploy)

SHOTS = (1, 2, 3)
SEEDS = range(5)
ALPHAS = (0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)
HEAD_LRS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)


def parse_cli_arguments() -> argparse.Namespace:
    """Analyse les arguments CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def embed_split(model: BiStreamMSSTClassifier, data_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Représentations normalisées (entrée de la couche linéaire finale) et étiquettes."""
    captured: list[np.ndarray] = []
    hook = model.classifier[2].register_forward_hook(lambda m, inp, out: captured.append(inp[0].numpy()))
    labels = []
    model.eval()
    with torch.no_grad():
        for features, targets in DataLoader(load_phonological_split_dataset(data_dir, split_name), batch_size=256):
            model(features)
            labels.append(targets.numpy())
    hook.remove()
    return np.concatenate(captured), np.concatenate(labels)


def enrollment_split(labels: np.ndarray, shots: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Indices d'inscription (k par signe ayant au moins k+1 exemples) et indices d'évaluation."""
    enroll = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) > shots:
            enroll.extend(rng.choice(idx, shots, replace=False))
    enroll = np.array(sorted(enroll), dtype=int)
    return enroll, np.setdiff1d(np.arange(len(labels)), enroll)


def prototype_scores(emb: np.ndarray, base_logits: np.ndarray, enroll: tuple[np.ndarray, np.ndarray], alpha: float) -> np.ndarray:
    """Logits du modèle + alpha * similarité cosinus aux prototypes du signeur (signes inscrits seulement)."""
    e_emb, e_lab = enroll
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    bonus = np.zeros_like(base_logits)
    for c in np.unique(e_lab):
        proto = e_emb[e_lab == c].mean(axis=0)
        bonus[:, c] = unit @ (proto / np.linalg.norm(proto))
    return base_logits + alpha * bonus


def finetuned_head_scores(head: torch.nn.Linear, emb: np.ndarray, enroll: tuple[np.ndarray, np.ndarray], lr: float) -> np.ndarray:
    """Réajuste la couche finale sur les exemples d'inscription (30 pas, rappel L2 vers les poids d'origine)."""
    w0, b0 = head.weight.detach().clone(), head.bias.detach().clone()
    w, b = w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    x, y = torch.from_numpy(enroll[0]), torch.from_numpy(enroll[1])
    opt = torch.optim.SGD([w, b], lr=lr)
    for _ in range(30 if lr > 0 else 0):
        opt.zero_grad()
        loss = F.cross_entropy(x @ w.T + b, y) + 1.0 * ((w - w0) ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (torch.from_numpy(emb) @ w.T + b).numpy()


def run_protocol(model, data: dict, shots: int, params: dict) -> dict[str, float]:
    """Exactitude moyenne (sur signeurs puis tirages) : base, prototypes et tête réajustée."""
    head = model.classifier[2]
    results = {"base": [], "prototypes": [], "head": []}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        per = {k: [] for k in results}
        for signer in np.unique(data["signers"]):
            rows = np.flatnonzero(data["signers"] == signer)
            emb, lab = data["emb"][rows], data["labels"][rows]
            enroll, rest = enrollment_split(lab, shots, rng)
            if len(enroll) == 0 or len(rest) == 0:
                continue
            with torch.no_grad():
                base = head(torch.from_numpy(emb[rest])).numpy()
            e = (emb[enroll], lab[enroll])
            truth = lab[rest]
            per["base"].append((base.argmax(1) == truth).mean())
            per["prototypes"].append((prototype_scores(emb[rest], base, e, params["alpha"]).argmax(1) == truth).mean())
            per["head"].append((finetuned_head_scores(head, emb[rest], e, params["lr"]).argmax(1) == truth).mean())
        for k in results:
            results[k].append(per[k])
    out = {k: float(np.mean(v)) for k, v in results.items()}
    base_by_signer = np.mean(results["base"], axis=0)
    for k in ("prototypes", "head"):
        gains = np.mean(results[k], axis=0) - base_by_signer
        out[f"{k}_worst_signer_base"] = float(base_by_signer.min())
        out[f"{k}_worst_signer_after"] = float(np.mean(results[k], axis=0)[base_by_signer.argmin()])
        out[f"{k}_signers_improved"] = int((gains > 0).sum())
        out[f"{k}_signers_hurt"] = int((gains < 0).sum())
    out["signers"] = len(base_by_signer)
    return out


def tune_on_validation(model, val: dict, shots: int) -> dict:
    """Choisit alpha (prototypes) et le pas (tête) qui maximisent l'exactitude des signeurs de validation."""
    best = {"alpha": 0.0, "lr": 0.0}
    scores = {}
    for alpha in ALPHAS:
        scores[("alpha", alpha)] = run_protocol(model, val, shots, {"alpha": alpha, "lr": 0.0})["prototypes"]
    for lr in HEAD_LRS:
        scores[("lr", lr)] = run_protocol(model, val, shots, {"alpha": 0.0, "lr": lr})["head"]
    best["alpha"] = max(ALPHAS, key=lambda a: scores[("alpha", a)])
    best["lr"] = max(HEAD_LRS, key=lambda lr: scores[("lr", lr)])
    return best


def main() -> int:
    """Mesure l'effet de 1, 2 et 3 exemples par signe sur les signeurs de test."""
    args = parse_cli_arguments()
    mapping = json.loads((args.data_dir / "class_mapping.json").read_text(encoding="utf-8"))
    model = BiStreamMSSTClassifier(ModelArchitectureConfig(input_dim=416, hidden_dim=192, num_classes=len(mapping["class_to_sign"])))
    model.load_state_dict(torch.load(args.model_path, weights_only=True))
    model.eval()

    splits = {}
    for name in ("val", "test"):
        emb, labels = embed_split(model, args.data_dir, name)
        splits[name] = {"emb": emb, "labels": labels, "signers": _deploy.split_signers(args.data_dir, name)}
        print(f"{name} : {len(labels)} séquences, {len(np.unique(splits[name]['signers']))} signeurs", flush=True)

    report = {"model": str(args.model_path), "classes": len(mapping["class_to_sign"]), "seeds": len(SEEDS), "by_shots": {}}
    for shots in SHOTS:
        params = tune_on_validation(model, splits["val"], shots)
        res = run_protocol(model, splits["test"], shots, params)
        report["by_shots"][str(shots)] = {"params_from_validation": params, **res}
        print(f"k={shots} {params} : base {res['base']:.1%} | prototypes {res['prototypes']:.1%} | tête {res['head']:.1%} "
              f"| pire signeur {res['prototypes_worst_signer_base']:.1%} -> {res['prototypes_worst_signer_after']:.1%}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "signer_adaptation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
