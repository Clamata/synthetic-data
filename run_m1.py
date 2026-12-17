"""Run Meeting 1 (real-data baselines, 5-seed training, test, and validation plot)."""

import json
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def run_cmd(cmd: str, env: dict | None = None) -> None:
    print(f"\n>>> Running: {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")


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

    run_cmd("synth-train --name m1-real --method real")
    run_cmd("synth-train --name m1-oversample --method oversample")
    run_cmd("synth-train --name m1-augment --method augment")

    strong_env = {**os.environ, "SYNTH_AUGMENT_VARIANT": "strong"}
    run_cmd(
        "synth-train --name m1-augment-strong --method augment --tag variant=strong",
        env=strong_env,
    )

    for name in ("m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"):
        run_cmd(f"synth-test --run {name}")

    runs = ["m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"]
    means_r, stds_r, means_f1, stds_f1 = [], [], [], []
    for name in runs:
        mr, sr, mf, sf = load_stats(Path("runs") / name / "results.json")
        means_r.append(mr)
        stds_r.append(sr)
        means_f1.append(mf)
        stds_f1.append(sf)

    Path("evidence").mkdir(exist_ok=True)
    x = np.arange(len(runs))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].bar(x, means_r, yerr=stds_r, capsize=4, color=["#64748b", "#3b82f6", "#10b981", "#f59e0b"])
    ax[0].set_xticks(x, runs, rotation=15)
    ax[0].set_ylim(0, 1.0)
    ax[0].set_ylabel("Egyptian Mau Recall (Val)")
    ax[0].set_title("Meeting 1 Baselines — Validation Recall")

    ax[1].bar(x, means_f1, yerr=stds_f1, capsize=4, color=["#64748b", "#3b82f6", "#10b981", "#f59e0b"])
    ax[1].set_xticks(x, runs, rotation=15)
    ax[1].set_ylim(0.7, 1.0)
    ax[1].set_ylabel("Macro-F1 (Val)")
    ax[1].set_title("Meeting 1 Baselines — Validation Macro-F1")

    plt.tight_layout()
    plt.savefig("evidence/m1_baselines.png", dpi=150)
    plt.close()
    print("\nSaved evidence/m1_baselines.png", flush=True)


if __name__ == "__main__":
    main()
