# Experiment Log

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian Mau recall compared with the imbalanced data?
- **How `oversample()` works:** Exact copies of the 15 Egyptian Mau training photos are repeated as evenly as possible using `divmod(budget, len(minority_photos))` and `rng.sample()` to draw the remainder. Every photo appears 3 or 4 times, ensuring balanced frequency and full reproducibility from the random seed.
- **How `augment()` works, and why these transforms:** `augment()` in `src/synthdata/balance.py` applies label-preserving geometric and photometric perturbations (`AUGMENT_TRANSFORMS`): `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=15)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`, and `RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05))`. These transforms preserve the distinctive spotted coat pattern and feline anatomy while ensuring each epoch sees diverse variations. A second variant (`m1-augment-strong`, selected via `SYNTH_AUGMENT_VARIANT=strong` -> `AUGMENT_STRONG_TRANSFORMS`) applies `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=35)`, `ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)`, `RandomPerspective(distortion_scale=0.3, p=0.6)`, and `RandomResizedCrop(256, scale=(0.7, 1.0))`.
- **How both functions were verified:** Unit tests in `tests/test_tools.py` (`test_oversample_balances_evenly_and_is_reproducible` and `test_augment_transforms_image_for_both_variants`) verify that `oversample()` returns exact length `budget=55` from the 15 minority photos with counts of 3 or 4 per photo (`max - min <= 1`) and identical output for the same `random.Random(seed)`, and that `augment()` (for both `standard` and `strong`) returns an `RGB` `PIL.Image.Image` whose pixels differ from the input.
- **Commands:**
  ```bash
  synth-train --name m1-real --method real
  synth-train --name m1-oversample --method oversample
  synth-train --name m1-augment --method augment
  SYNTH_AUGMENT_VARIANT=strong synth-train --name m1-augment-strong --method augment --tag variant=strong
  synth-test --run m1-real
  synth-test --run m1-oversample
  synth-test --run m1-augment
  synth-test --run m1-augment-strong
  ```
- **Results on validation:**
![Meeting 1 Baselines](evidence/m1_baselines.png)

| Run | Mean Recall (Val) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `m1-real` | 0.490 | 0.065 | 0.863 | 0.012 |
| `m1-oversample` | 0.660 | 0.065 | 0.893 | 0.017 |
| `m1-augment` | 0.680 | 0.057 | 0.890 | 0.016 |
| `m1-augment-strong` | 0.710 | 0.082 | 0.896 | 0.025 |

- **What I see (on validation):**
  1. `m1-real` suffers from severe minority under-recognition (`0.490 ± 0.065` val recall) due to the 15 vs 70 photo imbalance.
  2. `m1-oversample` increases validation recall to `0.660 ± 0.065`, showing that repeating minority examples forces classifier gradient updates to prioritize this class, though exact duplicates risk memorizing background features.
  3. `m1-augment` reaches `0.680 ± 0.057` validation recall (`0.890 ± 0.016` Macro-F1), while `m1-augment-strong` reaches `0.710 ± 0.082` validation recall (`0.896 ± 0.025` Macro-F1). On validation, `m1-augment-strong` is slightly higher (`+0.030`), well within the seed spread (`±0.057` vs `±0.082`), so the two augmentation variants are **not distinguishable** on validation, and `m1-augment` has lower seed-to-seed variance.
- **Test results of the baselines:**

| Run | Mean Recall (Test) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `m1-real` | 0.520 | 0.077 | 0.858 | 0.015 |
| `m1-oversample` | 0.667 | 0.041 | 0.877 | 0.006 |
| `m1-augment-strong` | 0.667 | 0.041 | 0.879 | 0.010 |
| `m1-augment` | 0.733 | 0.024 | 0.884 | 0.005 |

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

  synth-test --run m2-steps-10
  ```
- **Contact sheets:**
  - Evaluated all five 24-image contact sheets (`pools/m2-*/contact-sheet.jpg`, all committed in the repository):
    - *Distorted facial proportions / anatomy*: Elongated Oriental/serval-like muzzles and oversized ears (`#6 seed 1006`, `#20 seed 1020`, `#21 seed 1021`, `#22 seed 1022` in `m2-base`; `#6 seed 1006`, `#21 seed 1021` in `m2-steps-10`), awkward hunched posture (`#16 seed 1016`, `#18 seed 1018` in `m2-base`), facial/eye asymmetry (`#9 seed 1009`, `#21 seed 1021` in `m2-guidance-2.5`), and a split/extra tail (`#11 seed 1011` in `m2-prompts-varied`).
    - *Pattern confusion*: Thick dark tabby-like stripes on the neck/chest instead of distinct spots (`#11 seed 1011`, `#15 seed 1015` in `m2-base` and `m2-steps-10`).
    - *Eye-color drift & over-saturation*: Yellow/amber/orange eyes instead of gooseberry green (`#1 seed 1001`, `#4 seed 1004`, `#5 seed 1005`, `#8 seed 1008`, `#13 seed 1013` in `m2-base` and `m2-steps-10`; `#15 seed 1015`, `#22 seed 1022` in `m2-guidance-2.5`) and over-saturated neon-green eyes (`#10 seed 1010`, `#19 seed 1019` in `m2-base`; `#0 seed 1000`, `#15 seed 1015` in `m2-prompts-varied`).
    - *Framing collapse / extreme crops*: `m2-sdxl-turbo` (`pools/m2-sdxl-turbo/contact-sheet.jpg`) collapses almost exclusively to tightly cropped front-facing headshots (`#0`–`#23`, zero full-body poses), while `m2-prompts-varied` produces occasional extreme eye close-ups (`#0`, `#12`, `#18`) and a headless body crop (`#22 seed 1022`).
    - *Watermark remnants*: Faint signature/watermark text along the bottom edge (`#1`, `#12`, `#14` in `m2-base`; `#12 seed 1012` in `m2-steps-10` and `m2-guidance-2.5`; `#9 seed 1009`, `#14 seed 1014` in `m2-sdxl-turbo`).
- **Results on validation:**
![Meeting 2 Diffusion Pools](evidence/m2_comparison.png)

| Run | Mean Recall (Val) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `m2-sdxl-turbo` | 0.670 | 0.045 | 0.887 | 0.020 |
| `m2-base` | 0.770 | 0.045 | 0.905 | 0.015 |
| `m2-guidance-2.5` | 0.790 | 0.065 | 0.898 | 0.016 |
| `m2-prompts-varied` | 0.790 | 0.022 | 0.903 | 0.014 |
| `m2-steps-10` | 0.800 | 0.050 | 0.909 | 0.010 |

- **What I see:**
  - All four SD 1.5 settings (`m2-base` `0.770 ± 0.045`, `m2-guidance-2.5` `0.790 ± 0.065`, `m2-prompts-varied` `0.790 ± 0.022`, `m2-steps-10` `0.800 ± 0.050`) fall within each other's seed spread (`0.010–0.030` mean differences vs `±0.022–0.065` std), so **which SD 1.5 setting mattered most is not distinguishable** from 5 seeds alone.
  - Only `m2-sdxl-turbo` (`0.670 ± 0.045`) sits clearly below the SD 1.5 runs.
  - Practically, `m2-prompts-varied` had the lowest seed standard deviation (`0.022`), while `m2-steps-10` achieved the highest mean (`0.800`, Macro-F1 `0.909`) and halved generation time (~2.0 s/image vs 3.8 s).
- **Pool I take forward, and why:**
  - Selected `m2-steps-10` because it achieved the highest validation mean (`0.800` recall, `0.909` Macro-F1) at half the generation cost, even though the gap to the other SD 1.5 pools is within the seed spread.
- **Its test result, compared with the baselines:**

| Run | Mean Recall (Test) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `m1-real` | 0.520 | 0.077 | 0.858 | 0.015 |
| `m1-oversample` | 0.667 | 0.041 | 0.877 | 0.006 |
| `m1-augment` | 0.733 | 0.024 | 0.884 | 0.005 |
| `m2-steps-10` | 0.727 | 0.064 | 0.882 | 0.009 |

---

## Meeting 3 — Generating from Training Photos (`img2img` & `ip-adapter`)

- **Shared prompt across both sweeps:** `"a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes"` (SD 1.5, 30 steps, guidance 7.5, DPM-Solver, 110 images per pool from the 15 Egyptian Mau training photos).
- **Sweeps run:**
  - `img2img` (`--strength`): `0.3`, `0.5`, `0.7`, `0.9`
  - `ip-adapter` (`--ip-adapter-scale`): `0.3`, `0.5`, `0.7`, `1.0`
- **Results on validation (5 seeds each):**

![Meeting 3 img2img & IP-Adapter Sweeps](evidence/m3_sweeps.png)

| Run | Mode | Setting | Mean Recall (Val) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `m3-strength-0.3` | `img2img` | 0.3 | 0.730 | 0.057 | 0.892 | 0.014 |
| `m3-strength-0.5` | `img2img` | 0.5 | 0.750 | 0.061 | 0.900 | 0.008 |
| `m3-strength-0.7` | `img2img` | 0.7 | 0.770 | 0.076 | 0.902 | 0.020 |
| `m3-strength-0.9` ⭐ | `img2img` | 0.9 | **0.800** | 0.050 | **0.906** | 0.015 |
| `m3-ip-0.3` ⭐ | `ip-adapter` | 0.3 | **0.740** | 0.065 | **0.901** | 0.017 |
| `m3-ip-0.5` | `ip-adapter` | 0.5 | 0.700 | 0.035 | 0.893 | 0.015 |
| `m3-ip-0.7` | `ip-adapter` | 0.7 | 0.720 | 0.045 | 0.898 | 0.010 |
| `m3-ip-1.0` | `ip-adapter` | 1.0 | 0.730 | 0.057 | 0.899 | 0.014 |

- **Contact sheet analysis & how close synthetic images should be to the real photos:**
  - **Near copies (`m3-strength-0.3`, `m3-ip-1.0`):** At low `img2img` strength (`0.3`), the generated images are almost identical to the 15 training photos—preserving the exact pose, studio backdrop, and even unwanted artifacts such as photographer signatures/watermarks (e.g., `#2 seed 1002` `"Helms"` and `#5 seed 1005` `"© Chaman"` in `pools/m3-strength-0.3/contact-sheet.jpg`). Similarly, high `ip-adapter` scale (`1.0`) locks onto the source photo's studio backdrops (`#4`, `#5`, `#11`, `#19`), purple cushion (`#12`), and bottom watermark (`#20`), while also triggering 5 `SAFETY_BLOCKED` outputs (105/110 usable, e.g., `#8 seed 1008`). Because near copies add little new pose or background information, they yield lower validation recall (`0.730`).
  - **New poses and backgrounds (`m3-strength-0.9`, `m3-ip-0.3`):** Increasing `img2img` strength monotonically improves validation recall from `0.730` (`0.3`) to `0.800` (`0.9`), matching our best Meeting 2 text-to-image pool (`m2-steps-10`, `0.800`). At `strength=0.9`, poses and backgrounds change substantially (e.g., `#3`, `#13`, `#18` in `pools/m3-strength-0.9/contact-sheet.jpg`) and watermarks disappear (`#5`, `#20`), though occasional over-saturated eyes appear (`#7 seed 1007`). With `ip-adapter`, the lowest scale (`0.3`) performs best (`0.740` val recall) because it lets the text prompt generate diverse new poses and outdoor/indoor scenes (e.g., `#6`, `#10`, `#21` in `pools/m3-ip-0.3/contact-sheet.jpg`) while keeping the silver spotted coat and green eyes from the reference photo. Overall, synthetic images help most when they preserve breed-defining coat/eye traits **without** copying the original pose, background, or watermarks.
- **Test results of the best run of each mode (compared with Meetings 1 & 2):**

| Run | Mean Recall (Test) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `m1-real` | 0.520 | 0.077 | 0.858 | 0.015 |
| `m1-oversample` | 0.667 | 0.041 | 0.877 | 0.006 |
| `m1-augment` | **0.733** | 0.024 | **0.884** | 0.005 |
| `m2-steps-10` | 0.727 | 0.064 | 0.882 | 0.009 |
| `m3-ip-0.3` (best IP-Adapter) | 0.727 | 0.086 | **0.885** | 0.012 |
| `m3-strength-0.9` (best img2img) | 0.720 | 0.051 | 0.884 | 0.004 |

---

## Meeting 4 — Editing Training Photos (`inpaint` & `outpaint`)

- **Pools generated & trained (5 seeds each, SD 1.5 / SD 1.5 Inpainting, 110 attempts per pool):**
  - `m4-inpaint-one`: single background prompt (`"a photo of an egyptian mau cat sitting on a dark blue velvet sofa in a cozy living room"`), 106/110 usable (4 `SAFETY_BLOCKED`; `Egyptian_Mau_165` skipped due to empty trimap, so 14 source photos).
  - `m4-inpaint-varied`: 4 varied background prompts (wooden floor in sunlight, green garden lawn, window sill, patterned rug), 107/110 usable.
  - `m4-outpaint-1.25`: `--mode outpaint --outpaint-scale 1.25`, 108/110 usable.
  - `m4-outpaint-1.5`: `--mode outpaint --outpaint-scale 1.5`, 110/110 usable.
  - `m4-outpaint-2.0`: `--mode outpaint --outpaint-scale 2.0`, 110/110 usable.
- **Results on validation (5 seeds each):**

![Meeting 4 Inpaint & Outpaint Comparison](evidence/m4_comparison.png)

| Run | Mode | Setting | Mean Recall (Val) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `m4-inpaint-one` ⭐ | `inpaint` | 1 prompt (velvet sofa) | **0.710** | 0.055 | 0.878 | 0.015 |
| `m4-inpaint-varied` | `inpaint` | 4 varied prompts | 0.700 | **0.035** | **0.882** | 0.010 |
| `m4-outpaint-1.25` | `outpaint` | scale 1.25 | 0.650 | 0.050 | 0.885 | 0.014 |
| `m4-outpaint-1.5` | `outpaint` | scale 1.5 | 0.670 | 0.091 | 0.885 | 0.013 |
| `m4-outpaint-2.0` ⭐ | `outpaint` | scale 2.0 | **0.680** | 0.045 | **0.888** | 0.014 |

- **Contact sheet analysis, shortcuts, and typical editing failures:**
  - **Cat pixels preserved, but lower ceiling than M2/M3:** Because inpainting keeps the exact pixels of the 14 real cats, every synthetic image still has the exact same cat pose, camera angle, and fur crop. Changing only the background (`0.700–0.710` val recall) helps over `m1-real` (`0.490`) and `m1-oversample` (`0.660`), but cannot match generating new cat poses/views (`m2-steps-10` and `m3-strength-0.9`, both `0.800`).
  - **Single-background shortcut (`m4-inpaint-one` vs `m4-inpaint-varied`):** Although `m4-inpaint-one` slightly edged out `m4-inpaint-varied` on val recall (`0.710` vs `0.700`), it had higher variance (`0.055` vs `0.035`) and lower Macro-F1 (`0.878` vs `0.882` on val; `0.877` on test), indicating mild overfitting/confusion with indoor sofa scenes of other breeds.
  - **Typical inpainting failures:** In `pools/m4-inpaint-one/contact-sheet.jpg` (`#5 seed 1005`, `#7 seed 1007`, `#21`, `#22`) and `pools/m4-inpaint-varied/contact-sheet.jpg` (`#7`, `#15`, `#21`), the model sometimes hallucinates a **second cat** or extra striped limbs/tails in the masked background area adjacent to the real cat (~15–20% of images on the contact sheet).
  - **Typical outpainting failures (picture frames & collages):** On studio or plain-backdrop photos (`#2`, `#4`, `#5`, `#8`, `#11`, `#14`, `#19`, `#22`, `#23` in `pools/m4-outpaint-1.25/contact-sheet.jpg` and `pools/m4-outpaint-2.0/contact-sheet.jpg`), the outpainting model frequently paints a **literal picture frame / decorative border** around the original photo (~40% of images) or a multi-panel collage/extra cat head (`#15`, `#17` in `m4-outpaint-2.0`). Shrinking the cat to 50% size at scale `2.0` combined with artificial frames hurts test generalization (`0.600` test recall).
- **Test results of the best inpainted and outpainted runs (compared with Meetings 1–3):**

| Run | Mean Recall (Test) | Std Recall | Mean Macro-F1 | Std Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `m1-real` | 0.520 | 0.077 | 0.858 | 0.015 |
| `m1-oversample` | 0.667 | 0.041 | 0.877 | 0.006 |
| `m1-augment` | **0.733** | 0.024 | 0.884 | 0.005 |
| `m2-steps-10` | 0.727 | 0.064 | 0.882 | 0.009 |
| `m3-ip-0.3` (best IP-Adapter) | 0.727 | 0.086 | **0.885** | 0.012 |
| `m3-strength-0.9` (best img2img) | 0.720 | 0.051 | 0.884 | 0.004 |
| `m4-inpaint-one` (best inpaint) | 0.727 | 0.043 | 0.877 | 0.007 |
| `m4-outpaint-2.0` (best outpaint) | 0.600 | 0.071 | 0.866 | 0.009 |

---

## Meeting 5 — Final Comparison and Recommendation

- **Final comparison across all chosen runs (Meetings 1–4, 5 seeds each):**

![Final Comparison Validation vs Test](evidence/m5_final_comparison.png)

| Run | Val Recall | Test Recall | Δ vs `m1-oversample` (Test) | Δ vs `m1-augment` (Test) | Test Macro-F1 | Usable / 110 | Gen Time (T4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1-real` | 0.490 ± 0.065 | 0.520 ± 0.077 | −0.147 | −0.213 | 0.858 ± 0.015 | — | 0 min |
| `m1-oversample` | 0.660 ± 0.065 | 0.667 ± 0.041 | 0.000 | −0.067 | 0.877 ± 0.006 | — | 0 min |
| `m1-augment` | 0.680 ± 0.057 | **0.733 ± 0.024** | +0.067 | 0.000 | 0.884 ± 0.005 | — | 0 min |
| `m2-steps-10` (T2I) | **0.800 ± 0.050** | 0.727 ± 0.064 | +0.060 | −0.007 | 0.882 ± 0.009 | 110 / 110 | ~3.7 min |
| `m3-strength-0.9` (`img2img`) | **0.800 ± 0.050** | 0.720 ± 0.051 | +0.053 | −0.013 | 0.884 ± 0.004 | 110 / 110 | ~8.3 min |
| `m3-ip-0.3` (`ip-adapter`) | 0.740 ± 0.065 | 0.727 ± 0.086 | +0.060 | −0.007 | **0.885 ± 0.012** | 110 / 110 | ~9.0 min |
| `m4-inpaint-one` (`inpaint`) | 0.710 ± 0.055 | 0.727 ± 0.043 | +0.060 | −0.007 | 0.877 ± 0.007 | 106 / 110 | ~9.5 min |
| `m4-outpaint-2.0` (`outpaint`) | 0.680 ± 0.045 | 0.600 ± 0.071 | −0.067 | −0.133 | 0.866 ± 0.009 | 110 / 110 | ~9.6 min |

- **Did the validation ranking hold on the test set?**
  - **Partially, with important regression to the mean:** On validation (20 Egyptian Mau photos), `m2-steps-10` and `m3-strength-0.9` reached `0.800`, clearly ahead of `m1-augment` (`0.680`). On the unseen test set (30 Egyptian Mau photos), `m1-augment` rose to `0.733 ± 0.024` while the top diffusion runs settled tightly at `0.720–0.727` (with larger seed spread: `±0.043` to `±0.086`).
  - Why: Selecting the best hyperparameter on a 20-photo validation split introduces optimistic selection bias, and 30 test photos per breed with 5 seeds have standard errors comparable to the `0.007–0.013` differences between `m1-augment` and the top diffusion runs. Meanwhile, `m4-outpaint-2.0` dropped sharply from `0.680` (val) to `0.600` (test) due to shrinking the cat and introducing artificial picture-frame borders.

- **Answers to the Five Questions:**
  1. **Does any synthetic method beat oversampling and augmentation on the test photos?**
     - On mean test recall, the top diffusion runs (`m2-steps-10`, `m3-ip-0.3`, `m4-inpaint-one` at `0.727`, `m3-strength-0.9` at `0.720`) sit `+0.053` to `+0.060` above `m1-oversample` (`0.667 ± 0.041`) with comparable Macro-F1 (`0.882–0.885` vs `0.877`). However, because the seed standard deviations are `±0.041` (`m1-oversample`) and `±0.043` to `±0.086` (diffusion), **neither the gap to `m1-oversample` nor the `-0.007` to `-0.013` gap to `m1-augment` (`0.733 ± 0.024`) is distinguishable within the seed spread**.
  2. **Which generation setting mattered most in Meeting 2, and why?**
     - **Not distinguishable within the seed spread:** all four SD 1.5 settings (`m2-base` `0.770 ± 0.045`, `m2-guidance-2.5` `0.790 ± 0.065`, `m2-prompts-varied` `0.790 ± 0.022`, `m2-steps-10` `0.800 ± 0.050`) overlap within their 5-seed standard deviations. The clearest separation in Meeting 2 is architecture: SD 1.5 (`0.770–0.800`) outperformed `m2-sdxl-turbo` (`0.670 ± 0.045`). Practically, `m2-steps-10` halved generation time (~2.0 s/image vs ~3.8 s) and `m2-prompts-varied` gave the lowest seed std (`0.022`).
  3. **How close to the real photos should synthetic images be?**
     - **Far enough to create new poses and backgrounds, not near copies:** Near copies (`m3-strength-0.3`, `0.730` val recall; `m3-ip-1.0`, `0.730` val recall) preserve studio backdrops and photographer watermarks (`"Helms"`, `"© Chaman"`) and add little new information. High-variation settings (`m3-strength-0.9`, `0.800` val recall; `m3-ip-0.3`, `0.740` val recall / `0.727` test recall) perform best because they keep breed-defining silver spotted coat and green eyes while generating diverse scenes.
  4. **Does the classifier need new cats or new backgrounds?**
     - **Both, but new cat poses/views matter more than background-only edits:** Preserving the exact 14 real cats while replacing only the background (`m4-inpaint-one`: `0.710` val / `0.727` test; `m4-inpaint-varied`: `0.700` val) improves over oversampling (`0.667` test) but hits a lower validation ceiling (`0.710` vs `0.800`) and suffers from single-background shortcuts (`Macro-F1` drops to `0.877`) and hallucinated second cats.
  5. **What does each method cost in generation time and failed images?**
     - On a Tesla T4 GPU (110 attempts per pool): `m2-steps-10` takes ~3.7 min (110/110 usable), `m3-strength-0.9` ~8.3 min (110/110 usable), `m3-ip-0.3` ~9.0 min (110/110 usable; `m3-ip-1.0` had 5 `SAFETY_BLOCKED` -> 105/110), `m4-inpaint-one` ~9.5 min (106/110 usable + `Egyptian_Mau_165` skipped for empty trimap), and `m4-outpaint-2.0` ~9.6 min (110/110 usable, ~40% picture-frame artifacts). Standard augmentation (`m1-augment`) takes **0 min** of diffusion time and 0 failed images.

- **Recommendation: REVISE (do not replace standard augmentation with raw synthetic data alone):**
  - Top diffusion pools achieve `+0.053` to `+0.060` higher mean test recall than `m1-oversample` (`0.720–0.727` vs `0.667 ± 0.041`) without harming the other 7 breeds (`Macro-F1` `0.882–0.885`), though this difference is within the 5-seed spread (`±0.043–0.086`).
  - Because `m1-augment` achieves `0.733 ± 0.024` test recall at **zero generation cost** with lower variance, we recommend **revising** the synthetic pipeline before deploying it in production: combine `m1-augment` on the 15 real photos with filtered `m2-steps-10` / `m3-ip-0.3` images (removing watermarks, extra-cat hallucinations, and outpaint frames).

---

## Reproduction

To reproduce all five meetings (pool generation, 5-seed training, test evaluation), all plots in `evidence/`, and the final Meeting 5 comparison table without overwriting `EXPERIMENTS.md` or `REPORT.md`:

```bash
git clone https://github.com/Clamata/synthetic-data.git
cd synthetic-data && pip install -e . && synth-data && pytest
python run_m1.py && python run_m2.py && python run_m3.py && python run_m4.py && python run_m5.py
```

