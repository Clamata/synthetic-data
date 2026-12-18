# Synthetic Data Generation with Diffusion Models — Technical Report

**Author:** Klaudiusz (`Clamata`) | **Repository:** `https://github.com/Clamata/synthetic-data`  
**Question:** *Can images made by diffusion models improve recognition of Egyptian Mau, an underrepresented cat breed, without harming the other seven breeds?*

---

## 1. Experimental Protocol & Baselines (Meeting 1)

We use the fixed 8-breed Oxford-IIIT Pet split (`data/split.csv`): 70 training photos per majority breed and only **15** for Egyptian Mau, with **20 validation** and **30 test** photos per breed. Every method adds a fixed budget of **55** Egyptian Mau training examples (reaching 70 total) and fine-tunes ImageNet-pretrained `EfficientNet-B0` for 8 epochs across 5 random seeds (0–4).

On the real-data baselines (`src/synthdata/balance.py`), balancing the class immediately lifts Egyptian Mau recall over the unbalanced baseline (`m1-real`: **0.490** val / **0.520** test, Macro-F1 **0.858**):
- **`m1-oversample`** (exact duplicates): **0.660 ± 0.065** val / **0.667 ± 0.041** test recall (Macro-F1 **0.877**).
- **`m1-augment`** (flip, 15° rotation, 0.2 color jitter, mild affine): **0.680 ± 0.057** val / **0.733 ± 0.024** test recall (Macro-F1 **0.884**).
- **`m1-augment-strong`** (`SYNTH_AUGMENT_VARIANT=strong`: flip, 35° rotation, 0.4 jitter, perspective `0.3`, random resized crop): **0.710 ± 0.082** val recall (Macro-F1 **0.896**; **0.667 ± 0.041** test). Judged on validation, `m1-augment-strong` is slightly higher (`+0.030`), well within the seed spread (`±0.057` vs `±0.082`), so the two variants are not distinguishable on validation and `m1-augment` has lower variance. Both `oversample()` and `augment()` are verified by unit tests in `tests/test_tools.py`.

---

## 2. Diffusion Methods & Failure Modes (Meetings 2–4)

### Meeting 2 — Text-to-Image (`sd15` & `sdxl-turbo`, 550 images)
We generated 5 pools of 110 images each. All four SD 1.5 settings (`m2-base` **0.770 ± 0.045**, `m2-guidance-2.5` **0.790 ± 0.065**, `m2-prompts-varied` **0.790 ± 0.022**, `m2-steps-10` **0.800 ± 0.050**) overlap within their 5-seed spread, so which SD 1.5 setting mattered most is not distinguishable, while `sdxl-turbo` lagged at **0.670 ± 0.045**. Practically, `m2-steps-10` (prompt: *"a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes"*) achieved the highest validation mean (Macro-F1 **0.909**) and halved generation time (~2.0 s/image vs 3.8 s), while `m2-prompts-varied` gave the lowest seed variance (**±0.022**). On the Meeting 2 contact sheets (`pools/m2-*/contact-sheet.jpg`), concrete failure modes include elongated Oriental/serval-like muzzles (`#6 seed 1006`, `#21 seed 1021` in `m2-base` and `m2-steps-10`), facial asymmetry (`#9`, `#21` in `m2-guidance-2.5`), a split/extra tail (`#11` in `m2-prompts-varied`), tabby-like neck/chest striping (`#11`, `#15` in `m2-base` and `m2-steps-10`), yellow/amber eye-color drift (`#4`, `#5`, `#8`, `#13` in `m2-base`/`m2-steps-10`; `#15`, `#22` in `m2-guidance-2.5`), framing collapse to tight headshots in `m2-sdxl-turbo` (`#0`–`#23`), and faint bottom-edge watermark text (`#1`, `#12`, `#14` in `m2-base`; `#9`, `#14` in `m2-sdxl-turbo`).

### Meeting 3 — Training-Photo Conditioning (`img2img` & `ip-adapter`, 880 images)
Sweeping `img2img` `--strength` (`0.3, 0.5, 0.7, 0.9`) and `ip-adapter` `--ip-adapter-scale` (`0.3, 0.5, 0.7, 1.0`) showed a clear pattern: **near copies hurt diversity**.
- At `strength=0.3` (**0.730** val) and `ip-adapter-scale=1.0` (**0.730** val, 5 `SAFETY_BLOCKED`), generated images copied studio backdrops and photographer watermarks (`"Helms"`, `"© Chaman"`).
- Increasing `img2img` strength monotonically improved validation recall (`0.730 → 0.750 → 0.770 → 0.800` at `m3-strength-0.9`).
- Conversely, **lowest** IP-Adapter scale (`m3-ip-0.3`, **0.740** val) performed best because it let the text prompt vary poses and scenes while retaining the silver spotted coat and green eyes.

### Meeting 4 — Background Editing (`inpaint` & `outpaint`, 550 attempts)
Keeping the real cat pixels intact (`Egyptian_Mau_165` skipped for empty trimap) capped validation recall at **0.710** (`m4-inpaint-one`) and **0.700** (`m4-inpaint-varied`). Single-prompt inpainting exhibited higher variance (`0.055` vs `0.035`) and lower Macro-F1 (`0.878` vs `0.882`), signaling a mild velvet-sofa shortcut, and ~15–20% of inpainted images hallucinated a second cat or extra limbs in the background. Outpainting (`1.25`, `1.5`, `2.0`) reached **0.650–0.680** val recall, but painted literal picture frames around ~40% of studio photos, collapsing to **0.600** test recall at scale `2.0`.

---

## 3. Final Comparison: Validation vs. Test (Meeting 5)

![Final Comparison Validation vs Test](evidence/m5_final_comparison.png)

| Run | Val Recall | Test Recall | Δ vs `m1-oversample` | Δ vs `m1-augment` | Test Macro-F1 | Usable | Gen Time (T4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1-real` | 0.490 ± 0.065 | 0.520 ± 0.077 | −0.147 | −0.213 | 0.858 ± 0.015 | — | 0 min |
| `m1-oversample` | 0.660 ± 0.065 | 0.667 ± 0.041 | 0.000 | −0.067 | 0.877 ± 0.006 | — | 0 min |
| `m1-augment` | 0.680 ± 0.057 | **0.733 ± 0.024** | +0.067 | 0.000 | 0.884 ± 0.005 | — | 0 min |
| `m2-steps-10` | **0.800 ± 0.050** | 0.727 ± 0.064 | +0.060 | −0.007 | 0.882 ± 0.009 | 110/110 | ~3.7 min |
| `m3-strength-0.9` | **0.800 ± 0.050** | 0.720 ± 0.051 | +0.053 | −0.013 | 0.884 ± 0.004 | 110/110 | ~8.3 min |
| `m3-ip-0.3` | 0.740 ± 0.065 | 0.727 ± 0.086 | +0.060 | −0.007 | **0.885 ± 0.012** | 110/110 | ~9.0 min |
| `m4-inpaint-one` | 0.710 ± 0.055 | 0.727 ± 0.043 | +0.060 | −0.007 | 0.877 ± 0.007 | 106/110 | ~9.5 min |
| `m4-outpaint-2.0` | 0.680 ± 0.045 | 0.600 ± 0.071 | −0.067 | −0.133 | 0.866 ± 0.009 | 110/110 | ~9.6 min |

**Ranking & Uncertainty:** Validation gains (`0.800` vs `0.680`) regressed on the 30-photo test split: `m1-augment` reached **0.733 ± 0.024**, while the top diffusion runs clustered tightly at **0.720–0.727** with larger seed spread (`±0.043–0.086`). With 30 test images per breed and 5 seeds, both the `−0.007` to `−0.013` gap to `m1-augment` and the `+0.053` to `+0.060` gap over `m1-oversample` (**0.667 ± 0.041**) are within the combined seed spread (not distinguishable).

---

## 4. Recommendation & Reproduction

**Decision: REVISE.** Top diffusion pools (`m2-steps-10`, `m3-ip-0.3`, `m3-strength-0.9`, `m4-inpaint-one`) achieve `+0.053` to `+0.060` higher mean test recall than `m1-oversample` without harming the other seven breeds (`Macro-F1` **0.877–0.885**), though this difference lies within the 5-seed spread. Standard augmentation (`m1-augment`) matches or edges them out (**0.733 ± 0.024** test recall) with lower variance and **zero** GPU generation cost. For deployment, we recommend keeping `m1-augment` as the primary baseline and revising the synthetic pipeline to combine real augmentations with quality-filtered `m2-steps-10` / `m3-ip-0.3` images (filtering watermarks, extra-cat hallucinations, and outpaint frames).

**Reproduction (covers Meetings 1–5, final table, and plots without overwriting `EXPERIMENTS.md` or `REPORT.md`):**
```bash
git clone https://github.com/Clamata/synthetic-data.git
cd synthetic-data && pip install -e . && synth-data && pytest
python run_m1.py && python run_m2.py && python run_m3.py && python run_m4.py && python run_m5.py
```
