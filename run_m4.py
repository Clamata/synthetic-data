"""Run Meeting 4 (inpainting & outpainting, 5-seed training, test, and plots)."""

import glob
import json
import os
import subprocess
from pathlib import Path


def run_cmd(cmd: str) -> str:
    print(f"\n>>> Running: {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR (code {res.returncode}):\n{res.stderr}", flush=True)
        print(f"STDOUT:\n{res.stdout}", flush=True)
        raise RuntimeError(f"Command failed: {cmd}")
    print(res.stdout[-500:] if len(res.stdout) > 500 else res.stdout, flush=True)
    return res.stdout


def score_runs(pattern: str):
    scored = []
    for rpath in sorted(glob.glob(pattern)):
        with open(rpath) as f:
            data = json.load(f)
        recalls = [s["egyptian_mau_recall"] for s in data["seeds"]]
        f1s = [s["macro_f1"] for s in data["seeds"]]
        mean_rec = sum(recalls) / len(recalls)
        mean_f1 = sum(f1s) / len(f1s)
        scored.append((mean_rec, mean_f1, data["name"], data))
    scored.sort(reverse=True)
    return scored


def main():
    project_dir = Path("/content/project") if Path("/content/project").exists() else Path(__file__).resolve().parent
    os.chdir(project_dir)
    print("Working directory:", os.getcwd(), flush=True)

    print("\n==================================================", flush=True)
    print("STARTING MEETING 4: INPAINTING & OUTPAINTING", flush=True)
    print("==================================================", flush=True)

    # 1. Inpainting: single background prompt (shortcut test)
    p_one = "a photo of an egyptian mau cat sitting on a dark blue velvet sofa in a cozy living room"
    print("\n--- 1. m4-inpaint-one (single background prompt) ---", flush=True)
    run_cmd(f'synth-generate --name m4-inpaint-one --mode inpaint --prompt "{p_one}"')
    run_cmd("synth-train --name m4-inpaint-one --method synthetic --pool m4-inpaint-one --tag mode=inpaint --tag prompts=one")

    # 2. Inpainting: several varied background prompts
    p1 = "a photo of an egyptian mau cat sitting on a wooden floor in bright indoor sunlight"
    p2 = "a photo of an egyptian mau cat outdoors on a green garden lawn"
    p3 = "a photo of an egyptian mau cat resting on a window sill with soft daylight"
    p4 = "a photo of an egyptian mau cat on a patterned rug in a modern living room"
    print("\n--- 2. m4-inpaint-varied (4 background prompts) ---", flush=True)
    run_cmd(f'synth-generate --name m4-inpaint-varied --mode inpaint --prompt "{p1}" --prompt "{p2}" --prompt "{p3}" --prompt "{p4}"')
    run_cmd("synth-train --name m4-inpaint-varied --method synthetic --pool m4-inpaint-varied --tag mode=inpaint --tag prompts=varied")

    # 3. Outpainting at three scales: 1.25, 1.5, 2.0
    p_out = "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes, natural surroundings"
    for sc in [1.25, 1.5, 2.0]:
        name = f"m4-outpaint-{sc}"
        print(f"\n--- 3. {name} (outpaint, scale={sc}) ---", flush=True)
        run_cmd(f'synth-generate --name {name} --mode outpaint --outpaint-scale {sc} --prompt "{p_out}"')
        run_cmd(f"synth-train --name {name} --method synthetic --pool {name} --tag mode=outpaint --tag outpaint_scale={sc}")

    # 4. Select best inpaint and best outpaint on validation
    inpaint_scored = score_runs("runs/m4-inpaint-*/results.json")
    outpaint_scored = score_runs("runs/m4-outpaint-*/results.json")

    best_inpaint = inpaint_scored[0][2]
    best_outpaint = outpaint_scored[0][2]
    print(f"\n>>> Best inpaint: {best_inpaint} (Val Recall: {inpaint_scored[0][0]:.4f}, Macro-F1: {inpaint_scored[0][1]:.4f})", flush=True)
    print(f">>> Best outpaint: {best_outpaint} (Val Recall: {outpaint_scored[0][0]:.4f}, Macro-F1: {outpaint_scored[0][1]:.4f})", flush=True)

    # 5. Test both best runs
    run_cmd(f"synth-test --run {best_inpaint}")
    run_cmd(f"synth-test --run {best_outpaint}")

    # 6. Summary & Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    os.makedirs("evidence", exist_ok=True)

    val_rows = []
    for rp in sorted(glob.glob("runs/m4-*/results.json")):
        with open(rp) as f:
            d = json.load(f)
        recalls = [s["egyptian_mau_recall"] for s in d["seeds"]]
        f1s = [s["macro_f1"] for s in d["seeds"]]
        val_rows.append({
            "run": d["name"],
            "mean_recall": pd.Series(recalls).mean(),
            "std_recall": pd.Series(recalls).std(),
            "mean_f1": pd.Series(f1s).mean(),
            "std_f1": pd.Series(f1s).std(),
        })
    df_val = pd.DataFrame(val_rows)
    print("\n=== M4 VALIDATION SUMMARY ===", flush=True)
    print(df_val.to_string(index=False), flush=True)

    test_rows = []
    for rp in sorted(glob.glob("runs/m4-*/test-results.json")):
        with open(rp) as f:
            d = json.load(f)
        recalls = [s["egyptian_mau_recall"] for s in d["seeds"]]
        f1s = [s["macro_f1"] for s in d["seeds"]]
        test_rows.append({
            "run": d["name"],
            "mean_recall": pd.Series(recalls).mean(),
            "std_recall": pd.Series(recalls).std(),
            "mean_f1": pd.Series(f1s).mean(),
            "std_f1": pd.Series(f1s).std(),
        })
    df_test = pd.DataFrame(test_rows)
    print("\n=== M4 TEST SUMMARY ===", flush=True)
    print(df_test.to_string(index=False), flush=True)

    # Bar plot comparing M4 pools with M1-M3 best runs
    refs = [
        ("m1-real", 0.490, 0.065, "#95a5a6"),
        ("m1-augment", 0.680, 0.057, "#3498db"),
        ("m2-steps-10", 0.800, 0.050, "#27ae60"),
        ("m3-strength-0.9", 0.800, 0.050, "#e67e22"),
        ("m3-ip-0.3", 0.740, 0.065, "#8e44ad"),
    ]
    labels = [r[0] for r in refs] + df_val["run"].tolist()
    means = [r[1] for r in refs] + df_val["mean_recall"].tolist()
    stds = [r[2] for r in refs] + df_val["std_recall"].tolist()
    colors = [r[3] for r in refs] + ["#16a085" if "inpaint" in r else "#c0392b" for r in df_val["run"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = range(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9.5)
    ax.set_ylabel("Egyptian Mau Recall (Validation, 5 seeds)", fontsize=11)
    ax.set_title("Meeting 4 (Inpaint & Outpaint) vs Meetings 1-3", fontsize=12, fontweight="bold")
    ax.set_ylim(0.35, 0.95)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("evidence/m4_comparison.png", dpi=150)
    plt.close()

    run_cmd("tar -czf /content/m4_results_light.tar.gz evidence/m4_comparison.png pools/m4-*/contact-sheet.jpg pools/m4-*/pool.json runs/m4-*/results.json runs/m4-*/test-results.json")
    print("\nALL DONE! Saved /content/m4_results_light.tar.gz", flush=True)


if __name__ == "__main__":
    main()
