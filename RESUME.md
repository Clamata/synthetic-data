# 🔄 Synthetic Data Course — Resume & Session Guide

Ten plik zawiera pełne instrukcje do wznowienia lub kontynuacji sesji dla projektu **Synthetic Data Generation with Diffusion Models** (Patryk Bartkowiak, AMU / TCL Research Europe).

---

## 📌 Status projektu

- **Meeting 1 (Real-Data Baselines):** ✅ **100% ukończony**
  - Wykonano: `m1-real`, `m1-oversample`, `m1-augment`, `m1-augment-strong` (po 5 seedów = 20 modeli).
  - Ewaluowano na zbiorze testowym (`synth-test`).
- **Meeting 2 (Text-to-Image Generation):** ✅ **100% ukończony**
  - Wygenerowano 5 puli po 110 obrazów (550 obrazów): `m2-base`, `m2-guidance-2.5`, `m2-steps-10`, `m2-prompts-varied`, `m2-sdxl-turbo`.
  - Wytrenowano 25 modeli (5 seedów dla każdej puli).
  - Wybrano najlepszą pulę: `m2-steps-10` (Val Recall: **0.800**, Val Macro-F1: **0.909**).
  - Ewaluowano `m2-steps-10` na zbiorze testowym (`synth-test`): Test Recall: **0.727**, Test Macro-F1: **0.882**.
- **Meeting 3 (Generation from training photos - img2img / IP-Adapter):** ⬜ Gotowy do realizacji w razie potrzeby.
- **Meeting 4 (Editing training photos - inpaint / outpaint):** ⬜ Gotowy do realizacji w razie potrzeby.

---

## 🚀 Jak wznowić sesję w Antigravity (Prompt Resume)

Skopiuj i wklej poniższy tekst w nowej rozmowie lub po restarcie:

```text
Wznów sesję Synthetic Data.
Lokalne repozytorium: C:\Users\klaud\source\repos\synthetic-data-course
Plik podsumowania: C:\Users\klaud\Desktop\SYNTHETIC_DATA_SESSION.md
Meeting 1 i Meeting 2 są ukończone.
Colab notebook: https://colab.research.google.com/drive/1kaCoS_jFeOE1ArItO94rLhvNYw5r9B7H?authuser=1
Konto Colab: klamat20@st.amu.edu.pl
Archiwum z wynikami: /content/synthetic_data_full_solution.tar.gz
```

---

## 🌐 Środowisko Google Colab

- **URL Notebooka:** https://colab.research.google.com/drive/1kaCoS_jFeOE1ArItO94rLhvNYw5r9B7H?authuser=1
- **Akcelerator:** NVIDIA Tesla T4 GPU (15 GB VRAM)
- **Katalog roboczy:** `/content/project`
- **Paczka z wynikami (885 MB):** `/content/synthetic_data_full_solution.tar.gz`

### Ponowne podłączenie do Colaba (jeśli sesja wygasła)
W razie zresetowania środowiska Colab wystarczy uruchomić w komórce:

```bash
!cd /content && git clone https://github.com/patrykbart/synthetic-data-course-template.git project
%cd /content/project
!pip install -e .
!synth-data
```

Następnie wgrać `balance.py` i skrypty z lokalnego repozytorium:
- `C:\Users\klaud\source\repos\synthetic-data-course\src\synthdata\balance.py`
- `C:\Users\klaud\source\repos\synthetic-data-course\run_m2.py`

---

## 💻 Lokalne pliki i narzędzia

| Ścieżka | Opis |
|---|---|
| `C:\Users\klaud\Desktop\SYNTHETIC_DATA_SESSION.md` | Główny plik podsumowania na Pulpicie ze wszystkimi tabelami i metrykami |
| `C:\Users\klaud\source\repos\synthetic-data-course\EXPERIMENTS.md` | Pełny dziennik eksperymentów z analizą failure modes |
| `C:\Users\klaud\source\repos\synthetic-data-course\src\synthdata\balance.py` | Implementacja `oversample()` i `augment()` dla Meeting 1 |
| `C:\Users\klaud\source\repos\synthetic-data-course\run_m2.py` | Skrypt automatyzujący generację, trening i ewaluację Meeting 2 |
| `C:\Users\klaud\source\repos\synthetic-data-course\pipeline.py` | Skrypt pipeline'u end-to-end |

---

## 🧪 Przegląd komend CLI kursu

```bash
# 1. Pobranie i przygotowanie danych (Oxford-IIIT Pet)
synth-data

# 2. Trening baselinów (Meeting 1)
synth-train --name m1-real --method real
synth-train --name m1-oversample --method oversample
synth-train --name m1-augment --method augment
synth-train --name m1-augment-strong --method augment --tag variant=strong

# 3. Testowanie na zbiorze testowym
synth-test --run m1-real
synth-test --run m1-augment
synth-test --run m2-steps-10

# 4. Generowanie obrazów dyfuzyjnych (Meeting 2)
synth-generate --name m2-steps-10 --prompt "a photo of an egyptian mau cat, silver spotted coat, gooseberry green eyes" --steps 10
synth-train --name m2-steps-10 --method synthetic --pool m2-steps-10 --tag steps=10
```

---

## 🔗 Przydatne linki

- **Strona kursu (Meeting 1):** https://patrykbart.faculty.wmi.amu.edu.pl/teaching/synthetic-data-generation-with-diffusion-models/meeting-1/
- **Strona kursu (Meeting 2):** https://patrykbart.faculty.wmi.amu.edu.pl/teaching/synthetic-data-generation-with-diffusion-models/meeting-2/
- **Szablon GitHub:** https://github.com/patrykbart/synthetic-data-course-template
