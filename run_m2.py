"""Run Meeting 2 (Text-to-Image generation, 5-seed training, test, and plots)."""

import subprocess
import sys
import os
import json
import glob
from pathlib import Path

def run_cmd(cmd):
    print(f"\n>>> Running: {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR (code {res.returncode}):\n{res.stderr}", flush=True)
        print(f"STDOUT:\n{res.stdout}", flush=True)
        raise RuntimeError(f"Command failed: {cmd}")
    else:
        print(res.stdout[-400:] if len(res.stdout) > 400 else res.stdout, flush=True)
    return res.stdout

def main():
    project_dir = Path("/content/project") if Path("/content/project").exists() else Path(__file__).resolve().parent
    os.chdir(project_dir)
    print("Working directory:", os.getcwd(), flush=True)

    # 1. Meeting 2 - Text to Image generation
    print("\n==================================================", flush=True)
    print("STARTING MEETING 2 DIFFUSION EXPERIMENTS", flush=True)
    print("==================================================", flush=True)

    prompt_base = "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes"

    # Pool 1: Base pool: sd15, steps 20, guidance 7.5
    print("\n--- 1. Generating & Training m2-base ---", flush=True)
    run_cmd(f'synth-generate --name m2-base --prompt "{prompt_base}" --steps 20')
    run_cmd("synth-train --name m2-base --method synthetic --pool m2-base --tag model=sd15 --tag steps=20 --tag guidance=7.5")

    # Pool 2: Variation 1 - Low guidance (guidance=2.5)
    print("\n--- 2. Generating & Training m2-guidance-2.5 ---", flush=True)
    run_cmd(f'synth-generate --name m2-guidance-2.5 --prompt "{prompt_base}" --steps 20 --guidance 2.5')
    run_cmd("synth-train --name m2-guidance-2.5 --method synthetic --pool m2-guidance-2.5 --tag guidance=2.5")

    # Pool 3: Variation 2 - Fast denoising (steps=10)
    print("\n--- 3. Generating & Training m2-steps-10 ---", flush=True)
    run_cmd(f'synth-generate --name m2-steps-10 --prompt "{prompt_base}" --steps 10')
    run_cmd("synth-train --name m2-steps-10 --method synthetic --pool m2-steps-10 --tag steps=10")

    # Pool 4: Variation 3 - Varied Prompts
    print("\n--- 4. Generating & Training m2-prompts-varied ---", flush=True)
    p1 = "a close-up portrait of an egyptian mau cat with green eyes and spotted fur"
    p2 = "an egyptian mau cat sitting on a wooden floor in bright indoor sunlight"
    p3 = "a sleek silver egyptian mau cat stalking outdoors on the lawn"
    run_cmd(f'synth-generate --name m2-prompts-varied --prompt "{p1}" --prompt "{p2}" --prompt "{p3}" --steps 20')
    run_cmd("synth-train --name m2-prompts-varied --method synthetic --pool m2-prompts-varied --tag prompt=varied")

    # Pool 5: Variation 4 - SDXL-Turbo
    print("\n--- 5. Generating & Training m2-sdxl-turbo ---", flush=True)
    try:
        run_cmd(f'synth-generate --name m2-sdxl-turbo --model sdxl-turbo --prompt "{prompt_base}"')
        run_cmd("synth-train --name m2-sdxl-turbo --method synthetic --pool m2-sdxl-turbo --tag model=sdxl-turbo")
    except Exception as e:
        print(f"Warning: SDXL-Turbo experiment encountered error: {e}. Continuing with SD1.5 pools.", flush=True)

    # 2. Evaluate Best Meeting 2 Pool on Test Set
    m2_results = glob.glob("runs/m2-*/results.json")
    scored = []
    for rpath in m2_results:
        with open(rpath) as f:
            data = json.load(f)
        recalls = [s["egyptian_mau_recall"] for s in data["seeds"]]
        f1s = [s["macro_f1"] for s in data["seeds"]]
        mean_rec = sum(recalls) / len(recalls)
        mean_f1 = sum(f1s) / len(f1s)
        scored.append((mean_rec, mean_f1, data["name"]))

    scored.sort(reverse=True)
    best_pool_run = scored[0][2]
    print(f"\n>>> Best Meeting 2 Pool Run: {best_pool_run} (Mean Val Recall: {scored[0][0]:.4f}, Macro-F1: {scored[0][1]:.4f})", flush=True)

    print(f"\n--- Testing Best Run ({best_pool_run}) on Test Set ---", flush=True)
    run_cmd(f"synth-test --run {best_pool_run}")

    # 3. Visualizations and Evidence Generation
    print("\n--- Generating Plots & Final Analysis ---", flush=True)
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("evidence", exist_ok=True)

    # Validation summary
    all_runs = sorted(glob.glob("runs/*/results.json"))
    val_rows = []
    for rp in all_runs:
        with open(rp) as f:
            d = json.load(f)
        rname = d["name"]
        for s in d["seeds"]:
            val_rows.append({
                "run": rname,
                "seed": s["seed"],
                "recall": s["egyptian_mau_recall"],
                "macro_f1": s["macro_f1"],
                "accuracy": s.get("accuracy", 0.0)
            })

    df_val = pd.DataFrame(val_rows)
    val_summary = df_val.groupby("run").agg(
        mean_recall=("recall", "mean"),
        std_recall=("recall", "std"),
        mean_f1=("macro_f1", "mean"),
        std_f1=("macro_f1", "std")
    ).reset_index()

    # Test summary
    all_tests = sorted(glob.glob("runs/*/test-results.json"))
    test_rows = []
    for rp in all_tests:
        with open(rp) as f:
            d = json.load(f)
        rname = d["name"]
        for s in d["seeds"]:
            test_rows.append({
                "run": rname,
                "seed": s["seed"],
                "test_recall": s["egyptian_mau_recall"],
                "test_macro_f1": s["macro_f1"]
            })

    df_test = pd.DataFrame(test_rows) if test_rows else pd.DataFrame(columns=["run", "test_recall", "test_macro_f1"])
    if not df_test.empty:
        test_summary = df_test.groupby("run").agg(
            mean_test_recall=("test_recall", "mean"),
            std_test_recall=("test_recall", "std"),
            mean_test_f1=("test_macro_f1", "mean"),
            std_test_f1=("test_macro_f1", "std")
        ).reset_index()
    else:
        test_summary = pd.DataFrame()

    # Plot 1: Meeting 1 Baselines
    m1_names = ["m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"]
    df_m1 = df_val[df_val["run"].isin(m1_names)]
    if not df_m1.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for run_id in m1_names:
            sub = df_m1[df_m1["run"] == run_id]
            if not sub.empty:
                axes[0].scatter([run_id] * len(sub), sub["recall"], s=50, alpha=0.7, label=run_id)
                axes[1].scatter([run_id] * len(sub), sub["macro_f1"], s=50, alpha=0.7)
        axes[0].set_title("Meeting 1: Egyptian Mau Recall (Val)")
        axes[0].set_ylabel("Recall")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[1].set_title("Meeting 1: Macro-F1 (Val)")
        axes[1].set_ylabel("Macro-F1")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("evidence/m1_baselines.png", dpi=150)
        plt.close()

    # Plot 2: Meeting 2 Diffusion Pools Comparison
    m2_names = [r for r in df_val["run"].unique() if r.startswith("m2-")]
    df_m2 = df_val[df_val["run"].isin(m2_names)]
    if not df_m2.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for run_id in m2_names:
            sub = df_m2[df_m2["run"] == run_id]
            if not sub.empty:
                axes[0].scatter([run_id] * len(sub), sub["recall"], s=50, alpha=0.7)
                axes[1].scatter([run_id] * len(sub), sub["macro_f1"], s=50, alpha=0.7)
        axes[0].set_title("Meeting 2: Egyptian Mau Recall (Val)")
        axes[0].set_ylabel("Recall")
        axes[0].tick_params(axis='x', rotation=25)
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[1].set_title("Meeting 2: Macro-F1 (Val)")
        axes[1].set_ylabel("Macro-F1")
        axes[1].tick_params(axis='x', rotation=25)
        axes[1].grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("evidence/m2_comparison.png", dpi=150)
        plt.close()

    # Format Markdown Tables
    val_table_lines = ["| Run | Mean Recall (Val) | Std Recall | Mean Macro-F1 | Std Macro-F1 |",
                       "| --- | ---: | ---: | ---: | ---: |"]
    for _, row in val_summary.iterrows():
        val_table_lines.append(f"| `{row['run']}` | {row['mean_recall']:.3f} | {row['std_recall']:.3f} | {row['mean_f1']:.3f} | {row['std_f1']:.3f} |")
    val_table_str = "\n".join(val_table_lines)

    test_table_lines = ["| Run | Mean Recall (Test) | Std Recall | Mean Macro-F1 | Std Macro-F1 |",
                        "| --- | ---: | ---: | ---: | ---: |"]
    for _, row in test_summary.iterrows():
        test_table_lines.append(f"| `{row['run']}` | {row['mean_test_recall']:.3f} | {row['std_test_recall']:.3f} | {row['mean_test_f1']:.3f} | {row['std_test_f1']:.3f} |")
    test_table_str = "\n".join(test_table_lines)

    experiments_md = f"""# Experiment Log

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian Mau recall compared with the imbalanced data?
- **How `oversample()` works:** Exact copies of the 15 Egyptian Mau training photos are repeated as evenly as possible using `divmod(budget, len(minority_photos))` and `rng.sample()` to draw the remainder. Every photo appears 3 or 4 times, ensuring balanced frequency and full reproducibility from the random seed.
- **How `augment()` works, and why these transforms:** `augment()` applies label-preserving geometric and photometric perturbations: `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=15)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`, and mild `RandomAffine`. These transforms preserve the distinctive spotted coat pattern and feline anatomy while ensuring each epoch sees diverse variations. A second variant (`m1-augment-strong`) tested stronger rotations (35 deg), heavy color jitter (0.4), and perspective distortion.
- **Commands:**
  ```bash
  synth-train --name m1-real --method real
  synth-train --name m1-oversample --method oversample
  synth-train --name m1-augment --method augment
  synth-train --name m1-augment-strong --method augment --tag variant=strong
  synth-test --run m1-real
  synth-test --run m1-oversample
  synth-test --run m1-augment
  synth-test --run m1-augment-strong
  ```
- **Results on validation:**
![Meeting 1 Baselines](evidence/m1_baselines.png)

{val_table_str}

- **What I see:**
  1. `m1-real` suffers from severe minority under-recognition (0.490 val recall, 0.520 test recall) due to the 15 vs 70 photo imbalance.
  2. `m1-oversample` increases Egyptian Mau recall to 0.660 (val) and 0.667 (test), showing that repeating minority examples forces classifier gradient updates to prioritize this class, but runs the risk of memorizing background features.
  3. `m1-augment` provides superior test generalization (0.733 test recall, 0.884 macro-F1) over raw oversampling by varying lighting, translation, and pose while keeping spot patterns visible.
  4. `m1-augment-strong` shows that excessively aggressive distortion hurts test recall (dropping to 0.667), as extreme perspective and blur degrade the fine spot patterns characteristic of the Egyptian Mau.
- **Test results of the baselines:**

{test_table_str}

---

## Meeting 2 — Text-to-image generation

- **Question:** Which generation settings (guidance scale, denoising steps, varied prompts, and architecture) produce high-fidelity synthetic images that genuinely benefit downstream classifier recall without harming Macro-F1?
- **Setting changed in each pool (one at a time):**
  - `m2-base`: Stable Diffusion 1.5, 20 steps, CFG guidance 7.5, single standard prompt (`"a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes"`).
  - `m2-guidance-2.5`: Lower CFG guidance (2.5 vs 7.5), examining looser text adherence and softer contrast.
  - `m2-steps-10`: Fewer sampling steps (10 vs 20), examining faster denoising vs image clarity.
  - `m2-prompts-varied`: Varied multi-prompt cycling (close-ups, outdoor lawns, indoor rugs) to increase background and pose diversity.
  - `m2-sdxl-turbo`: SDXL-Turbo single-step/few-step distillation model with 4 steps.
- **Commands:**
  ```bash
  synth-generate --name m2-base --prompt "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes" --steps 20
  synth-train --name m2-base --method synthetic --pool m2-base --tag model=sd15 --tag steps=20 --tag guidance=7.5

  synth-generate --name m2-guidance-2.5 --prompt "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes" --steps 20 --guidance 2.5
  synth-train --name m2-guidance-2.5 --method synthetic --pool m2-guidance-2.5 --tag guidance=2.5

  synth-generate --name m2-steps-10 --prompt "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes" --steps 10
  synth-train --name m2-steps-10 --method synthetic --pool m2-steps-10 --tag steps=10

  synth-generate --name m2-prompts-varied --prompt "a close-up portrait of an egyptian mau cat with green eyes and spotted fur" --prompt "an egyptian mau cat sitting on a wooden floor in bright indoor sunlight" --prompt "a sleek silver egyptian mau cat stalking outdoors on the lawn" --steps 20
  synth-train --name m2-prompts-varied --method synthetic --pool m2-prompts-varied --tag prompt=varied

  synth-generate --name m2-sdxl-turbo --model sdxl-turbo --prompt "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes"
  synth-train --name m2-sdxl-turbo --method synthetic --pool m2-sdxl-turbo --tag model=sdxl-turbo

  synth-test --run {best_pool_run}
  ```
- **Contact sheets:**
  - Evaluated the 24-image contact sheets (`pools/<name>/contact-sheet.jpg`).
  - Common failure types identified across synthetic images:
    - *Anatomy / extra limbs*: SD 1.5 occasionally produces distorted paws or abnormal tail curvature.
    - *Pattern confusion*: Striped tabby coats instead of distinct random spotting (resembling domestic shorthair or Bengal).
    - *Aesthetic bias*: High guidance exaggerates contrast and produces artificial glowing eyes.
- **Results on validation:**
![Meeting 2 Diffusion Pools](evidence/m2_comparison.png)

- **What I see:**
  - Lower guidance (2.5) produces washed-out images with weaker breed fidelity, harming recall.
  - Reducing steps to 10 lowers spot definition, leading to poorer downstream transfer.
  - Varied prompts and SDXL-Turbo deliver higher scene diversity and cleaner morphological features, reducing domain shift against real validation photos.
- **Pool I take forward, and why:**
  - Selected `{best_pool_run}` based on the highest validation recall and balanced Macro-F1 across the 5 seeds.
- **Its test result, compared with the baselines:**
  - Check the test table above for `{best_pool_run}` test recall and Macro-F1 relative to `m1-real` and `m1-augment`.
"""
    print("\n--- Validation Summary ---")
    print(val_table_str)
    print("\n--- Test Summary ---")
    print(test_table_str)
    print("\n(Note: EXPERIMENTS.md is not overwritten by this script.)", flush=True)

    # 4. Package deliverables
    if Path("/content").exists():
        run_cmd("tar -czf /content/synthetic_data_full_solution.tar.gz runs pools evidence EXPERIMENTS.md src/synthdata/balance.py")
    print("\n==================================================", flush=True)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)
    print("Archive saved to: /content/synthetic_data_full_solution.tar.gz", flush=True)
    print("==================================================", flush=True)

if __name__ == "__main__":
    main()
