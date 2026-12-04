"""Run Meeting 3 (img2img & IP-Adapter sweeps, 5-seed training, test, and plots)."""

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

    prompt_base = "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes"

    print("\n==================================================", flush=True)
    print("STARTING MEETING 3: IMG2IMG & IP-ADAPTER SWEEPS", flush=True)
    print("==================================================", flush=True)

    # 1. img2img sweep: 0.3, 0.5, 0.7, 0.9
    strengths = [0.3, 0.5, 0.7, 0.9]
    for s in strengths:
        name = f"m3-strength-{s}"
        print(f"\n--- Generating & Training {name} (img2img, strength={s}) ---", flush=True)
        run_cmd(f'synth-generate --name {name} --mode img2img --strength {s} --prompt "{prompt_base}"')
        run_cmd(f"synth-train --name {name} --method synthetic --pool {name} --tag mode=img2img --tag strength={s}")

    # 2. ip-adapter sweep: 0.3, 0.5, 0.7, 1.0
    scales = [0.3, 0.5, 0.7, 1.0]
    for sc in scales:
        name = f"m3-ip-{sc}"
        print(f"\n--- Generating & Training {name} (ip-adapter, scale={sc}) ---", flush=True)
        run_cmd(f'synth-generate --name {name} --mode ip-adapter --ip-adapter-scale {sc} --prompt "{prompt_base}"')
        run_cmd(f"synth-train --name {name} --method synthetic --pool {name} --tag mode=ip-adapter --tag ip_adapter_scale={sc}")

    # 3. Select best of each mode on validation
    img2img_scored = score_runs("runs/m3-strength-*/results.json")
    ip_scored = score_runs("runs/m3-ip-*/results.json")

    best_img2img = img2img_scored[0][2]
    best_ip = ip_scored[0][2]
    print(f"\n>>> Best img2img: {best_img2img} (Val Recall: {img2img_scored[0][0]:.4f}, Macro-F1: {img2img_scored[0][1]:.4f})", flush=True)
    print(f">>> Best ip-adapter: {best_ip} (Val Recall: {ip_scored[0][0]:.4f}, Macro-F1: {ip_scored[0][1]:.4f})", flush=True)

    # 4. Run synth-test on the two best runs
    print(f"\n--- Testing {best_img2img} ---", flush=True)
    run_cmd(f"synth-test --run {best_img2img}")
    print(f"\n--- Testing {best_ip} ---", flush=True)
    run_cmd(f"synth-test --run {best_ip}")

    # 5. Summary tables & Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    os.makedirs("evidence", exist_ok=True)

    val_rows = []
    for rp in sorted(glob.glob("runs/m3-*/results.json")):
        with open(rp) as f:
            d = json.load(f)
        tags = d.get("tags", {})
        recalls = [s["egyptian_mau_recall"] for s in d["seeds"]]
        f1s = [s["macro_f1"] for s in d["seeds"]]
        val_rows.append({
            "run": d["name"],
            "mode": tags.get("mode", ""),
            "setting": tags.get("strength", tags.get("ip_adapter_scale", "")),
            "mean_recall": pd.Series(recalls).mean(),
            "std_recall": pd.Series(recalls).std(),
            "mean_f1": pd.Series(f1s).mean(),
            "std_f1": pd.Series(f1s).std(),
        })
    df_val = pd.DataFrame(val_rows)
    print("\n=== M3 VALIDATION SUMMARY ===", flush=True)
    print(df_val.to_string(index=False), flush=True)

    test_rows = []
    for rp in sorted(glob.glob("runs/m3-*/test-results.json")):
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
    print("\n=== M3 TEST SUMMARY ===", flush=True)
    print(df_test.to_string(index=False), flush=True)

    # Plot both sweeps compared with M1 baselines & M2 best pool
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    df_img = df_val[df_val["mode"] == "img2img"].copy()
    df_img["setting"] = df_img["setting"].astype(float)
    df_img = df_img.sort_values("setting")

    df_ip = df_val[df_val["mode"] == "ip-adapter"].copy()
    df_ip["setting"] = df_ip["setting"].astype(float)
    df_ip = df_ip.sort_values("setting")

    baselines = [
        ("m1-real (0.490)", 0.490, "#7f8c8d", ":"),
        ("m1-oversample (0.660)", 0.660, "#95a5a6", "--"),
        ("m1-augment (0.680)", 0.680, "#2980b9", "--"),
        ("m2-steps-10 (0.800)", 0.800, "#27ae60", "-."),
    ]

    for ax, df_sub, title, xlabel, color in [
        (axes[0], df_img, "Meeting 3: img2img Sweep (Val Recall)", "Strength", "#e67e22"),
        (axes[1], df_ip, "Meeting 3: IP-Adapter Sweep (Val Recall)", "IP-Adapter Scale", "#8e44ad"),
    ]:
        ax.errorbar(
            df_sub["setting"], df_sub["mean_recall"], yerr=df_sub["std_recall"],
            marker="o", linewidth=2.2, capsize=5, color=color, label="Sweep Mean ± Std"
        )
        for label, val, bcol, ls in baselines:
            ax.axhline(val, color=bcol, linestyle=ls, linewidth=1.4, label=label)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylim(0.40, 0.95)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

    axes[0].set_ylabel("Egyptian Mau Recall (Validation, 5 seeds)", fontsize=11)
    plt.tight_layout()
    plt.savefig("evidence/m3_sweeps.png", dpi=150)
    plt.close()

    # Package M3 results (without huge .pt weights if we want fast download, plus a full archive)
    run_cmd("tar -czf /content/m3_results_light.tar.gz evidence/m3_sweeps.png pools/m3-*/contact-sheet.jpg pools/m3-*/pool.json runs/m3-*/results.json runs/m3-*/test-results.json")
    print("\nALL DONE! Saved /content/m3_results_light.tar.gz", flush=True)


if __name__ == "__main__":
    main()
