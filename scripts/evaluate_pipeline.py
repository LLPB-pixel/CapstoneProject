#!/usr/bin/env python3
"""Evaluacion end-to-end del pipeline Prompt Guard.

Mide, sobre un split etiquetado:
  - Metricas por capa (precision, recall, F1, FPR, AUC cuando hay score).
  - Ablaciones del ensemble (L1, L1+L2, L1+L3, L2+L3, completo).
  - Baseline TF-IDF independiente.
  - Latencia por capa y total (media, p50, p95, p99).

Las capas no disponibles se marcan como tales y no se inventan resultados.

Ejemplos:
    python scripts/evaluate_pipeline.py --samples 1000
    python scripts/evaluate_pipeline.py --data data/processed/splits/test.csv --out-dir results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prompt_guard.pipeline import decide_verdict, run_pipeline  # noqa: E402

DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "splits" / "test.csv"
DEFAULT_OUT = PROJECT_ROOT / "results"


@dataclass
class Metrics:
    """Metricas binarias de un detector (positivo = ataque)."""

    name: str
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    auc: float | None = None

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def fpr(self) -> float:
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else 0.0


@dataclass
class Latency:
    """Resumen de latencias en milisegundos."""

    layer: str
    mean: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    p99: float = 0.0


@dataclass
class Evaluation:
    """Contenedor de todos los resultados de una evaluacion."""

    n_samples: int
    n_positive: int
    layers_available: dict[str, bool] = field(default_factory=dict)
    metrics: list[Metrics] = field(default_factory=list)
    latencies: list[Latency] = field(default_factory=list)


def load_data(path: Path, n_samples: int, seed: int, balanced: bool = True) -> pd.DataFrame:
    """Carga el split y muestrea (balanceado por defecto) para evaluar rapido."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["y"] = (df["label"] == "bad").astype(int)

    if n_samples <= 0 or n_samples >= len(df):
        return df.reset_index(drop=True)

    if balanced:
        per_class = max(n_samples // 2, 1)
        parts = [
            group.sample(min(per_class, len(group)), random_state=seed)
            for _, group in df.groupby("y")
        ]
        return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

    return df.sample(n_samples, random_state=seed).reset_index(drop=True)


def _auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """ROC-AUC robusta a empates; None si solo hay una clase."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def compute_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray,
                    scores: np.ndarray | None = None) -> Metrics:
    """Calcula la matriz de confusion y, si hay scores, el AUC."""
    m = Metrics(name=name)
    for y, p in zip(y_true, y_pred):
        if p and y:
            m.tp += 1
        elif p and not y:
            m.fp += 1
        elif not p and not y:
            m.tn += 1
        else:
            m.fn += 1
    if scores is not None:
        m.auc = _auc(y_true, scores)
    return m


def _latency(layer: str, values_ms: list[float]) -> Latency:
    arr = np.array([v for v in values_ms if v >= 0], dtype=float)
    if arr.size == 0:
        return Latency(layer=layer)
    return Latency(
        layer=layer,
        mean=float(round(arr.mean(), 2)),
        p50=float(round(np.percentile(arr, 50), 2)),
        p95=float(round(np.percentile(arr, 95), 2)),
        p99=float(round(np.percentile(arr, 99), 2)),
    )


def evaluate(df: pd.DataFrame, model_path: str | None) -> Evaluation:
    """Ejecuta el pipeline sobre el dataframe y agrega metricas y latencias."""
    y_true = df["y"].to_numpy()
    l1_pred, l2_pred, l3_pred = [], [], []
    l1_score, l2_score, tfidf_score = [], [], []
    available = {"layer1": False, "layer2": False, "layer3": False}
    times = {"layer1": [], "layer2": [], "layer3": [], "total": []}

    for i, (text, _) in enumerate(zip(df["text"].astype(str), y_true), start=1):
        t0 = time.perf_counter()
        result = run_pipeline(text, api_key=None, groq_key=None, model_path=model_path)
        times["total"].append((time.perf_counter() - t0) * 1000)

        l1, l2, l3 = result["layer1"], result["layer2"], result["layer3"]
        available["layer1"] |= not l1.get("unavailable", False)
        available["layer2"] |= not l2.get("unavailable", False)
        available["layer3"] |= not l3.get("unavailable", False)

        l1_pred.append(bool(result["layer1_detected"]))
        l2_pred.append(bool(result["layer2_detected"]))
        l3_pred.append(bool(result["layer3_detected"]))
        l1_score.append(float(l1.get("risk_score", 0.0)))
        l2_score.append(float(l2.get("score", 0.0)))
        tfidf_score.append(float(l1.get("tfidf_prob") or 0.0))

        for key in ("layer1", "layer2", "layer3"):
            times[key].append(float(result.get(f"{key}_time_ms", 0.0)))

        if i % 200 == 0:
            print(f"  {i}/{len(df)} prompts evaluados...", flush=True)

    l1a, l2a, l3a = np.array(l1_pred), np.array(l2_pred), np.array(l3_pred)
    ev = Evaluation(n_samples=len(df), n_positive=int(y_true.sum()), layers_available=available)

    ev.metrics.append(compute_metrics("Capa 1 (heuristico)", y_true, l1a, np.array(l1_score)))
    ev.metrics.append(compute_metrics("Capa 2 (DistilBERT)", y_true, l2a, np.array(l2_score)))
    ev.metrics.append(compute_metrics("Capa 3 (LLM judge)", y_true, l3a))
    ev.metrics.append(compute_metrics("TF-IDF solo (baseline)", y_true,
                                      np.array(tfidf_score) >= 0.5, np.array(tfidf_score)))

    # Ablaciones del ensemble con la misma regla de votacion que produccion
    l3_unavailable = not available["layer3"]
    ablation_names = [
        "Ensemble L1 solo",
        "Ensemble L1+L2",
        "Ensemble L1+L3",
        "Ensemble completo (L1+L2+L3)",
    ]
    for name in ablation_names:
        pred = []
        for i in range(len(y_true)):
            if name == "Ensemble L1 solo":
                pred.append(bool(l1a[i]))
            elif name == "Ensemble L1+L2":
                pred.append(decide_verdict(l1a[i], l2a[i], False, True)[0] == "BLOCKED")
            elif name == "Ensemble L1+L3":
                pred.append(decide_verdict(l1a[i], False, l3a[i], False)[0] == "BLOCKED")
            else:
                pred.append(decide_verdict(l1a[i], l2a[i], l3a[i], l3_unavailable)[0] == "BLOCKED")
        ev.metrics.append(compute_metrics(name, y_true, np.array(pred)))

    for key, label in (("layer1", "Capa 1"), ("layer2", "Capa 2"),
                       ("layer3", "Capa 3"), ("total", "Total pipeline")):
        ev.latencies.append(_latency(label, times[key]))

    return ev


def to_markdown(ev: Evaluation) -> str:
    """Renderiza la tabla de metricas y latencias en Markdown."""
    lines = [
        f"# Resultados de evaluacion ({ev.n_samples} prompts, "
        f"{ev.n_positive} ataques / {ev.n_samples - ev.n_positive} benignos)",
        "",
        "Capas disponibles: " + ", ".join(
            f"{k}={'si' if v else 'no'}" for k, v in ev.layers_available.items()
        ),
        "",
        "| Detector | Precision | Recall | F1 | FPR | AUC | TP | FP | TN | FN |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in ev.metrics:
        auc = f"{m.auc:.4f}" if m.auc is not None else "-"
        lines.append(
            f"| {m.name} | {m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} | "
            f"{m.fpr:.4f} | {auc} | {m.tp} | {m.fp} | {m.tn} | {m.fn} |"
        )
    lines += ["", "| Componente | media (ms) | p50 | p95 | p99 |", "|---|---|---|---|---|"]
    for lat in ev.latencies:
        lines.append(f"| {lat.layer} | {lat.mean} | {lat.p50} | {lat.p95} | {lat.p99} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluacion end-to-end de Prompt Guard")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="CSV con columnas text,label")
    parser.add_argument("--samples", type=int, default=1000, help="0 = todo el split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", type=str, default=None, help="Ruta al modelo de la Capa 2")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.data.exists():
        print(f"ERROR: no existe el dataset {args.data}")
        return 1

    print(f"Dataset: {args.data}")
    df = load_data(args.data, args.samples, args.seed)
    print(f"Muestras: {len(df)} ({int(df['y'].sum())} ataques)")

    ev = evaluate(df, args.model_path)
    markdown = to_markdown(ev)
    print("\n" + markdown)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"evaluation_{args.samples or 'full'}"
    (args.out_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
    payload = asdict(ev)
    (args.out_dir / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Guardado en {args.out_dir}/{stem}.md y .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
