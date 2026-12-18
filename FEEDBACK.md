# Feedback — Synthetic Data Generation with Diffusion Models

Reviewed commit: `66a7ec8`

- Meetings 1–2: the runs, pools and plots your write-up relies on are not in the repository. Commit them, and commit the manifest of every pool.
- Meeting 2: the failure types are generic and come with no example images. Name the failures you actually see on the contact sheets and point to specific images.
- Several conclusions rest on differences smaller than the seed spread. This includes the claim that synthetic pools reliably beat oversampling and which Meeting 2 setting mattered most; report these as not distinguishable, as you already do for the gap to augmentation.
- Meeting 1: judge the augmentation variant on validation, not on test. On validation it was slightly better, within the seed spread. Also show how you checked that both functions do what you intended, and make the variant's description match its code.
- The reproduction commands don't reproduce the submission. Give commands that cover all meetings and the final table and plot, and that don't overwrite your write-up.
