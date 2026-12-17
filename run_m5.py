"""Generate Meeting 5 final comparison table (stdout) and plot (evidence/m5_final_comparison.png)."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CHOSEN_RUNS = [
    ("m1-real", "Unbalanced baseline"),
    ("m1-oversample", "Oversample"),
    ("m1-augment", "Augment"),
    ("m2-steps-10", "T2I (10 steps)"),
    ("m3-strength-0.9", "img2img (0.9)"),
    ("m3-ip-0.3", "IP-Adapter (0.3)"),
    ("m4-inpaint-one", "Inpaint (1 scene)"),
    ("m4-outpaint-2.0", "Outpaint (2.0)"),
]


def load_stats(path: Path) -> tuple[float, float, float, float]:
    data = json.loads(path.read_text())
    recalls = [s["egyptian_mau_recall"] for s in data["seeds"]]
    f1s = [s["macro_f1"] for s in data["seeds"]]
    return (
        float(np.mean(recalls)),
        float(np.std(recalls, ddof=1)),
        float(np.mean(f1s)),
        float(np.std(f1s, ddof=1)),
    )


def main() -> None:
    project_dir = Path("/content/project") if Path("/content/project").exists() else Path(__file__).resolve().parent
    os.chdir(project_dir)

    rows = []
    for name, label in CHOSEN_RUNS:
        val_path = Path("runs") / name / "results.json"
        test_path = Path("runs") / name / "test-results.json"
        if not val_path.exists() or not test_path.exists():
            raise SystemExit(f"Missing {val_path} or {test_path}; run Meetings 1-4 first.")
        vr, vs, _, _ = load_stats(val_path)
        tr, ts, tf, tfs = load_stats(test_path)
        rows.append((name, label, vr, vs, tr, ts, tf, tfs))

    oversample_tr = next(r[4] for r in rows if r[0] == "m1-oversample")
    augment_tr = next(r[4] for r in rows if r[0] == "m1-augment")

    print("| Run | Val Recall | Test Recall | d vs oversample | d vs augment | Test Macro-F1 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, _, vr, vs, tr, ts, tf, tfs in rows:
        print(
            f"| `{name}` | {vr:.3f} +/- {vs:.3f} | {tr:.3f} +/- {ts:.3f} | "
            f"{tr - oversample_tr:+.3f} | {tr - augment_tr:+.3f} | {tf:.3f} +/- {tfs:.3f} |"
        )

    Path("evidence").mkdir(exist_ok=True)
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, [r[2] for r in rows], width, yerr=[r[3] for r in rows], capsize=3, label="Val Recall", color="#60a5fa")
    ax.bar(x + width / 2, [r[4] for r in rows], width, yerr=[r[5] for r in rows], capsize=3, label="Test Recall", color="#2563eb")
    ax.set_xticks(x, [r[0] for r in rows], rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Egyptian Mau Recall")
    ax.set_title("Meeting 5 Final Comparison — Validation vs Test Recall (5 seeds)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("evidence/m5_final_comparison.png", dpi=150)
    plt.close()
    print("\nSaved evidence/m5_final_comparison.png", flush=True)


if __name__ == "__main__":
    main()
