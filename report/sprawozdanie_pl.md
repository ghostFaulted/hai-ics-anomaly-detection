# Wykrywanie anomalii i ataków w wielowymiarowej telemetrii ICS (HAI 23.05) z wykorzystaniem PyTorch LSTM-VAE

**Repozytorium:** <https://github.com/ghostFaulted/hai-ics-anomaly-detection>  
**Wydanie modelu:** `v1.0.0-model` (GitHub Releases)

---

## 1. Opis projektu (kryterium 4.a)

Celem projektu jest zaprojektowanie, implementacja i rzetelna ewaluacja kompletnego potoku uczenia maszynowego oraz inżynierii danych do wykrywania anomalii i cyberataków w wielowymiarowych szeregach czasowych systemów przemysłowych (ICS/SCADA).

Projekt łączy trzy obszary praktyczne:
1. **Data Engineering:** odtwarzalne pobieranie dużych plików z Git LFS po HTTPS bez wymogu instalacji `git-lfs`, weryfikacja integralności SHA-256, strumieniowa konwersja CSV → Parquet (`zstd`) bezpieczna dla 16 GB RAM, walidacja schematów oraz serializacja parametrów przetwarzania w czystym formacie JSON (bez `pickle`).
2. **Bezpieczeństwo i systemy sprzętowe (ICS/OT):** analiza rzeczywistego stanowiska sprzętowo-programowego *Hardware-in-the-Loop* (kocioł Emerson, turbina GE, instalacja uzdatniania wody FESTO, sterownik Siemens S7-300) poddawanego atakom manipulującym nastawami, czujnikami i aktuatorami.
3. **Uczenie głębokie i metodologia ewaluacji:** budowa wariacyjnego autoenkodera sekwencyjnego **PyTorch `LSTM-VAE`** (z ablacją deterministycznego `LSTM-AE` i regularyzacji $\beta$-KL) oraz uczciwe porównanie z metodami klasycznymi (`PCA`, `Ridge-AR`, `IsolationForest`) bez zawyżania wyników techniką *point-adjustment* i bez strojenia progów na zbiorze testowym.

---

## 2. Matematyczny opis problemu (kryterium 4.b)

### 2.1. Rodzaj zadania
Rozważamy **nienadzorowane (półnadzorowane) wykrywanie anomalii w wielowymiarowych szeregach czasowych** (*unsupervised multivariate time-series anomaly detection*): w trakcie uczenia model obserwuje wyłącznie dane reprezentujące normalną pracę instalacji, natomiast na etapie ewaluacji i wdrożenia klasyfikuje obserwacje binarnie jako normalne ($0$) lub anomalne/atak ($1$).

### 2.2. Formalizacja danych wejściowych i wyniku
Niech dany będzie dyskretny wielowymiarowy szereg czasowy o częstotliwości 1 Hz:
$$\{x_t\}_{t=1}^{N}, \qquad x_t \in \mathbb{R}^{F},$$
gdzie $F = 66$ oznacza liczbę aktywnych (niestatycznych na zbiorze uczącym) kanałów sensorycznych i sterujących. Dla ustalonej długości przyczynowego (*causal*) okna czasowego $T = 60$ s definiujemy macierz okna kończącego się w chwili $t \ge T$:
$$X_t = \begin{bmatrix} x_{t-T+1}^\top \\ \vdots \\ x_t^\top \end{bmatrix} \in \mathbb{R}^{T \times F}.$$

Zbiór uczący zawiera wyłącznie okna normalne $\mathcal{D}_{\text{train}} = \{X^{(i)}\}_{i=1}^{m}$ (bez etykiet ataków). Model uczy się odwzorowania rekonstrukcji $f_\theta : \mathbb{R}^{T \times F} \to \mathbb{R}^{T \times F}$, $\hat{X}_t = f_\theta(X_t)$.

### 2.3. Funkcja oceny i reguła decyzyjna
Dla każdego okna $X_t$ wyznaczamy nieujemny wynik anomalii $s(X_t) \in \mathbb{R}_{\ge 0}$ w dwóch wariantach:
* **Błąd punktu końcowego (`last_step`, ściśle przyczynowy):**
  $$s_{\text{last}}(X_t) = \frac{1}{F} \sum_{f=1}^{F} \left(X_{t,T,f} - \hat{X}_{t,T,f}\right)^2$$
* **Błąd uśredniony po oknie (`window_mean`, wygładzony czasowo):**
  $$s_{\text{mean}}(X_t) = \frac{1}{TF} \sum_{\tau=1}^{T} \sum_{f=1}^{F} \left(X_{t,\tau,f} - \hat{X}_{t,\tau,f}\right)^2$$

Oczekiwany wynik binarny dla chwili $t$ definiujemy jako:
$$\hat{y}_t = \mathbb{I}\!\left[s(X_t) > \tau\right],$$
gdzie próg decyzyjny $\tau$ jest wyznaczany **wyłącznie na normalnym zbiorze walidacyjnym** jako kwantyl rzędu $q = 0.999$:
$$\tau = Q_{0.999}\!\left(\{s(X) : X \in \mathcal{D}_{\text{val}}\}\right).$$

Dodatkowo w celach diagnostycznych (atrybucja przyczyny źródłowej, *root-cause attribution*) dla zaalarmowanego okna zwracamy błąd przypadający na poszczególne kanały:
$$\mathrm{err}_f(X_t) = \frac{1}{T} \sum_{\tau=1}^{T} \left(X_{t,\tau,f} - \hat{X}_{t,\tau,f}\right)^2, \qquad f \in \{1,\dots,F\}.$$

### 2.4. Metryki jakości
Z uwagi na silną niezrównoważoność klas (`4.0045%` ataków w teście) `accuracy` jest miarą mylącą (stały klasyfikator zerowy osiąga `96.0%`). Głównymi metrykami (`pos_label=1`, `average="binary"`) są:
* **PR-AUC** (*Average Precision*), **ROC-AUC**,
* **Precision** $= \frac{TP}{TP+FP}$, **Recall** $= \frac{TP}{TP+FN}$, **$F_1$** $= \frac{2 \cdot P \cdot R}{P+R}$,
* **FPR** $= \frac{FP}{FP+TN}$ oraz macierz pomyłek w konwencji `scikit-learn`: $\begin{bmatrix}TN & FP \\ FN & TP\end{bmatrix}$.

---

## 3. Dane wejściowe, wyjściowe i przygotowanie danych (kryterium 4.c)

### 3.1. Źródło i struktura zbioru `HAI 23.05`
Wykorzystano oficjalny zbiór **`HAI 23.05`** (`icsdataset/hai`, przypięty commit `2a814ce`, publikacja KISTI/NSR DOI: `10.22711/idr/978`). Pobrano 8 plików głównych SCADA (86 tagów pomiarowych i sterujących; pominięto osobne pliki `end-*` HAIEnd z 225 wewnętrznymi tagami DCS). Surowe dane (~657 MiB CSV) **nie są dołączone do archiwum/repozytorium** — pobiera je skrypt `scripts/download_data.py`.

| Plik źródłowy | Rozmiar CSV | Rozmiar Parquet (`zstd`) | Liczba wierszy (1 Hz) | Zakres czasu | Ataki | Wyrównanie etykiet |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `hai-train1.csv` | 154.89 MiB | 24.06 MiB | 280 800 | `2022-08-04 18:00:01` – `08-08 00:00:00` | 0 | brak (norma) |
| `hai-train2.csv` | 161.29 MiB | 24.90 MiB | 291 600 | `2022-08-13 07:00:01` – `08-16 16:00:00` | 0 | brak (norma) |
| `hai-train3.csv` | 69.40 MiB | 10.90 MiB | 126 000 | `2022-08-19 16:00:01` – `08-21 03:00:00` | 0 | brak (norma) |
| `hai-train4.csv` | 109.19 MiB | 16.78 MiB | 198 000 | `2022-08-22 17:00:01` – `08-25 00:00:00` | 0 | brak (norma) |
| `hai-test1.csv` + `label-test1.csv` | 29.81 + 1.18 MiB | — | 54 000 | `2022-08-12 16:00:01` – `08-13 07:00:00` | 2 981 (`5.52%`) | `timestamp_exact` |
| `hai-test2.csv` + `label-test2.csv` | 126.79 + 4.29 MiB | — | 230 400 | `2022-08-17 00:00:01` – `08-19 16:00:00` | 8 403 (`3.65%`) | `positional_minute_verified` |

Wszystkie pliki mają `NaN = 0` oraz `gaps > 1s = 0`. Skrót SHA-256 pliku `hai-train1.csv` (`53007b0ba604...`) jest dodatkowo krzyżowo weryfikowany z referencją NSR.

### 3.2. Wykryte anomalie i właściwości zbioru danych (audyt `ingest.py` i `audit_dataset.py`)
1. **Defekt formatu znaczników czasu w `label-test2.csv`:** plik zachowuje pełną kolejność 1 Hz (230 400 wierszy), lecz znaczniki czasu zostały obcięte do minut (`YYYY-MM-DD HH:MM`), generując 226 559 duplikatów. Zamiast destrukcyjnego `drop_duplicates()`, zastosowano **weryfikowane wiersz po wierszu wyrównanie pozycyjne 1:1** (asercja `data_ts.floor('min') == label_ts` z wynikiem **0 rozbieżności** na 230 400 wierszach).
2. **Przeplatanie czasowe plików `train` i `test`:** `hai-test1` kończy się dokładnie 1 s przed początkiem `hai-train2`, a `hai-test2` — 1 s przed początkiem `hai-train3`. Z tego powodu okna przesuwne są budowane wyłącznie wewnątrz pojedynczych plików (nigdy nie przekraczają granic plików).
3. **20 tagów stałych na zbiorze uczącym:** spośród 86 tagów dokładnie 20 ma zerową wariancję na wszystkich 896 400 wierszach treningowych (np. `P1_PIT01_HH`, `P2_Emerg`, `P2_OnOff`, `P2_TripEx`, `P3_LH01`, `P3_LL01`). Zgodnie z zasadą braku wycieku danych są one odrzucane wyłącznie na podstawie `train_normal` (pozostaje **66 aktywnych cech**). Audyt *post-hoc* (nieużywany w uczeniu!) wykazał, że w `hai-test2` dwa z nich są **bezbłędnymi deterministycznymi sygnałami ataku**:
   * `P2_Emerg` (baza `0.0`): 94 zmiany → **`TP = 94, FP = 0`** (`Precision = 1.0000`, `Recall = 0.0112`),
   * `P2_OnOff` (baza `1.0`): 115 zmian → **`TP = 115, FP = 0`** (`Precision = 1.0000`, `Recall = 0.0137`).
4. **Długotrwałość ataków:** wszystkie 52 incydenty (`14` w `test1`, `38` w `test2`) są długimi interwałami:
   * `hai-test1`: `min = 56 s`, `mediana = 159.5 s`, `max = 628 s` (`92.86% ≥ 60 s`),
   * `hai-test2`: `min = 61 s`, `mediana = 132.0 s`, `max = 2 052 s` (`100% ≥ 60 s`).
5. **Niestacjonarność normalnego reżimu pracy:** ostatnie 20% plików treningowych (`val_normal`) wykazuje istotne przesunięcie punktu pracy względem pierwszych 80% na kluczowych tagach kotła i zaworów, np. `P1_PP04SP` (`|mean| = 1.08`, `var = 1.59`), `P1_PCV02Z` (`|mean| = 0.88`, `var = 1.49`), `P1_LIT01` (`var = 1.37`).

### 3.3. Podział danych bez wycieku i efektywność pamięciowa
* Wewnątrz każdego z czterech plików `hai-train*`: pierwsze **80%** → `train_normal` (`717 120` wierszy), następnie **przerwa buforowa `gap = 60` wierszy** (brak nakładania się okien), końcowe **20%** → `val_normal` (`179 040` wierszy).
* Zbiór testowy (`hai-test1` + `hai-test2`) daje dokładnie **`284 282` ocenianych punktów końcowych** (`4.0045%` klasy pozytywnej).
* **Standaryzacja (`FeaturePreprocessor`):** średnia i odchylenie standardowe są dopasowywane (`fit`) wyłącznie na `train_normal` (w `float64`) i zapisywane w `artifacts/preprocessor.json`.
* **Leniwe oknowanie (`SlidingWindowDataset`):** w pamięci przechowywane są dwuwymiarowe tablice `float32` (~190 MB zamiast ~11.4 GB dla zmaterializowanego tensora 3D przy $T=60$). Przy `train_stride=5` daje to `143 380` okien uczących; na walidacji i teście stosowane jest `eval_stride=1` (`178 804` i `284 282` okien).
* **Przykłady I/O (`samples/`):** `samples/input_sample.parquet` to 500-wierszowy wycinek z `hai-test1` wokół ataku `2022-08-12 19:22:26`, a `samples/output_sample.json` zawiera wynik działania `infer.py` (441 okien, **100 wykrytych anomalii**, `22.68%`, oraz `top-5` przypisanych tagów SCADA).

---

## 4. Opis algorytmu, treningu i uruchomienia (kryterium 4.d)

### 4.1. Architektura `SequenceLSTMVAE` (oraz ablacja `LSTM-AE`)
Zastosowano sekwencyjny model **Encoder–Decoder oparty na sieciach LSTM**:
* **Enkoder:** 2-warstwowy `LSTM` (`hidden_dim = 128`, `dropout = 0.1`) przetwarzający okno $X \in \mathbb{R}^{60 \times 66}$. W każdym kroku komórka LSTM aktualizuje stan komórki $c_t$ i ukryty $h_t$ za pomocą bramek wejścia ($i_t$), zapominania ($f_t$) i wyjścia ($o_t$):
  $$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f), \quad i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i),$$
  $$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o), \quad c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_c x_t + U_c h_{t-1} + b_c), \quad h_t = o_t \odot \tanh(c_t).$$
* **Wąskie gardło wariacyjne (reparameterization trick):** ostatni stan ukryty $h_T \in \mathbb{R}^{128}$ mapowany jest liniowo na parametry rozkładu Gaussa $\mu \in \mathbb{R}^d$ i $\log\sigma^2 = \mathrm{clamp}(W_\sigma h_T + b_\sigma, -10, 10)$. Podczas treningu próbkowanie realizowane jest różniczkowalnie:
  $$z = \mu + \exp\!\left(\tfrac{1}{2}\log\sigma^2\right) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I_d).$$
  Podczas ewaluacji i inferencji przyjmowany jest deterministyczny środek $z = \mu$. Dla ablacji `LSTM-AE` warstwa $\log\sigma^2$ jest wyłączona ($\beta = 0$).
* **Dekoder:** wektor $z$ jest rzutowany poprzez `tanh(Linear(d, 128))`, powtarzany na $T=60$ kroków czasowych, przetwarzany przez 2-warstwowy `LSTM` (`128`) i warstwę liniową `Linear(128, 66)` do rekonstrukcji $\hat{X} \in \mathbb{R}^{60 \times 66}$.
* Liczba parametrów trenowalnych: `513 506` (`LSTM-AE`), `517 634` (`LSTM-VAE, d=32`), `529 986` (`LSTM-VAE, d=64`).

### 4.2. Funkcja kosztu ($\beta$-VAE ELBO) i optymalizacja
Minimalizowana funkcja kosztu łączy średni błąd kwadratowy rekonstrukcji oraz dywergencję KL względem standardowego rozkładu normalnego (uśrednioną po wymiarach ukrytych $d$ dla równowagi skali z MSE):
$$\mathcal{L}(X, \hat{X}) = \underbrace{\frac{1}{TF}\sum_{\tau=1}^{T}\sum_{f=1}^{F}(X_{\tau,f} - \hat{X}_{\tau,f})^2}_{\mathrm{MSE}_{\mathrm{rec}}} + \beta \cdot \underbrace{\left(-\frac{1}{2d}\sum_{j=1}^{d}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)\right)}_{\mathrm{KL}_{\mathrm{mean}}}.$$

* **KL-annealing:** współczynnik $\beta$ narasta liniowo od $0$ do $\beta_{\max}$ przez pierwsze 5 epok, zapobiegając zjawisku *posterior collapse*.
* **Optymalizator:** `AdamW` (`lr = 10^{-3}`, `weight_decay = 10^{-4}`, `batch_size = 256`, `float32`, `seed = 42`). Parametry podzielono na grupy `param_groups`, **wykluczając wszystkie obciążenia `bias`** (w tym `bias_ih_l*` oraz `bias_hh_l*` w `nn.LSTM`) z regularyzacji L2.
* **Stabilizacja i Early Stopping:** zastosowano przycinanie normy gradientu (`grad_clip_norm = 1.0`) oraz `EarlyStopping` (`patience = 6`) monitorujący walidacyjny ELBO **obliczany przy stałym $\beta_{\max}$ na zbiorze `val_normal`** (co eliminuje artefakt rosnącego $\beta$ w fazie rozgrzewki i gwarantuje brak wycieku z `test`).

### 4.3. Modele referencyjne (baselines)
Wszystkie modele oceniano na dokładnie tym samym zbiorze przyczynowych punktów końcowych `t >= 59`:
* **`PCA` (wykład 07):** rozkład własny macierzy kowariancji `train_normal` (24/66 składowych, `95.00%` wyjaśnionej wariancji), błąd rekonstrukcji punktu $\|x_t - \hat{x}_t\|_2^2 / F$.
* **Przyczynowy `Ridge-AR`:** regresja grzbietowa przewidująca $x_t$ z opóźnień $[1, 2, 3, 5, 10, 30]$ s (strumieniowe równania normalne w `float64`, wyraz wolny niepodlegający karze L2, $\alpha = 1.0$ dobrany wyłącznie na `val_normal` MSE).
* **`IsolationForest`:** 200 drzew na deterministycznej podpróbce 100 000 punktów `train_normal`.

### 4.4. Instrukcja odtworzenia wyników i uruchomienia
```bash
# 1. Środowisko (zalecane uv; dostępny także requirements.txt dla pip)
uv sync

# 2. Szybki test inferencji z gotowymi wagami (bez pobierania 657 MiB danych)
uv run python scripts/download_model.py
uv run python scripts/infer.py --input samples/input_sample.parquet --output samples/output_sample.json

# 3. Pełne odtworzenie od zera (lub skrypt run_all.sh / run_all.ps1)
uv run python scripts/download_data.py
uv run python scripts/audit_dataset.py
uv run python scripts/run_baselines.py
uv run python scripts/train.py --model lstm_ae
uv run python scripts/train.py --model lstm_vae --beta-max 0.05 --out-dir artifacts/lstm_vae
uv run python scripts/train.py --model lstm_vae --beta-max 0.005 --out-dir artifacts/lstm_vae_b0005
uv run python scripts/train.py --model lstm_vae --beta-max 0.005 --latent-dim 64 --out-dir artifacts/lstm_vae_b0005_l64
uv run python scripts/evaluate.py

# 4. Testy jednostkowe i kontrola stylu
uv run pytest -v
uv run ruff check src scripts tests
```

---

## 5. Wyniki, analiza i wnioski (kryterium 4.e)

### 5.1. Porównanie wszystkich modeli (`hai-test1` + `hai-test2`, `284 282` punkty)
Wszystkie progi dobrano bez nadzoru (`q = 0.999` na `val_normal`). Kolumna `oracleF1` stanowi wyłącznie teoretyczne górne ograniczenie (nigdy nieużywane do wyboru modelu ani progu). Model **`LSTM-VAE (β=0.005, d=32) ★`** został wybrany spośród wariantów VAE na podstawie najniższego błędu na `val_normal` (`va_rec = 0.2650`, `va_elbo_ref = 0.2732`).

| Model | Tryb | PR-AUC | ROC-AUC | F1 | Precision | Recall | oracleF1 | `test1` PR | `test2` PR | ms/1k (GPU/CPU) | Param. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA (24 składowe, 95% var)** | `point` | **0.3507** | **0.7083** | **0.4156** | **0.791** | **0.282** | 0.4215 | **0.5287** | **0.3228** | **0.25** (CPU) | 24 |
| Ridge-AR (lagi 1..30) | `point` | 0.1658 | 0.6311 | 0.0848 | 0.626 | 0.046 | 0.2526 | 0.1071 | 0.1915 | 0.79 (CPU) | — |
| IsolationForest | `point` | 0.0934 | 0.6269 | 0.0680 | 0.287 | 0.039 | 0.1543 | 0.2012 | 0.0996 | 10.24 (CPU) | — |
| LSTM-AE ($\beta=0, d=32$) | `window_mean` | 0.3190 | 0.6724 | 0.3705 | 0.702 | 0.252 | **0.4273** | 0.4618 | 0.3014 | 37.53 (GPU) | 513 506 |
| LSTM-AE ($\beta=0, d=32$) | `last_step` | 0.3082 | 0.6702 | 0.2996 | 0.733 | 0.188 | 0.3768 | 0.3758 | 0.3080 | 37.53 (GPU) | 513 506 |
| LSTM-VAE ($\beta=0.05, d=32$) | `window_mean` | 0.2938 | 0.6731 | 0.3673 | 0.697 | 0.249 | 0.3953 | 0.3832 | 0.2852 | 35.97 (GPU) | 517 634 |
| LSTM-VAE ($\beta=0.05, d=32$) | `last_step` | 0.2979 | 0.6789 | 0.3148 | 0.724 | 0.201 | 0.3604 | 0.3431 | 0.3017 | 35.97 (GPU) | 517 634 |
| **LSTM-VAE ($\beta=0.005, d=32$) ★** | `window_mean` | 0.2988 | 0.6916 | 0.3700 | 0.701 | 0.251 | 0.4057 | 0.4341 | 0.2961 | 31.95 (GPU) | 517 634 |
| LSTM-VAE ($\beta=0.005, d=32$) ★ | `last_step` | 0.3129 | 0.6993 | 0.3097 | 0.737 | 0.196 | 0.3793 | 0.4086 | 0.3127 | 31.95 (GPU) | 517 634 |
| LSTM-VAE ($\beta=0.005, d=64$) | `window_mean` | 0.3048 | 0.6874 | 0.3705 | 0.705 | 0.251 | 0.3993 | 0.4148 | 0.2992 | 31.67 (GPU) | 529 986 |
| LSTM-VAE ($\beta=0.005, d=64$) | `last_step` | 0.3197 | 0.7005 | 0.3125 | 0.735 | 0.198 | 0.3834 | 0.4084 | 0.3152 | 31.67 (GPU) | 529 986 |

*Odsetek fałszywych alarmów (`FPR`) przy `q=0.999` wynosi **`0.31%`** dla `PCA` (`848 / 272 898`) oraz **`0.45%`** dla `LSTM-AE` i `LSTM-VAE ★` (`1 215–1 217 / 272 898`).*

### 5.2. Wykresy diagnostyczne i atrybucja przyczyny źródłowej

![Krzywe uczenia i dywergencja KL](figures/training_curves.png)

*Obserwacja:* wyraźna ~2-krotna luka między `train_recon` (~0.11–0.15) a `val_recon` (~0.23–0.32) wynika z rzeczywistego dryfu punktu pracy w `val_normal` (m.in. `P1_PP04SP`, `P1_PCV02Z`). Zmniejszenie $\beta_{\max}$ z `0.05` do `0.005` zredukowało nadmierną regularyzację KL (`va_rec`: `0.3154 → 0.2650`) bez kolapsu przestrzeni ukrytej (`KL > 1.2` nats/dim) i podniosło `ROC-AUC` z `0.6789` do `0.6993–0.7005`.

![Krzywe Precision-Recall i ROC](figures/pr_roc_curves.png)

![Macierze pomyłek](figures/confusion_matrices.png)

![Oś czasu detekcji na hai-test1](figures/timeline_detection.png)

*Obserwacja:* `Ridge-AR` generuje gęsty grzebień fałszywych skoków na normalnej telemetrii, podczas gdy na długotrwałych atakach (56–2 052 s) jego reszta predykcji szybko zanika. `LSTM-VAE ★` generuje bardzo wyraźne piki (do `score = 45.94`, ~49× powyżej progu $\tau = 0.932$) na głównych atakach sterowania zaworami i ciśnieniem, natomiast słabiej reaguje na ataki niskiej amplitudy.

![Atrybucja tagów SCADA](figures/root_cause_attribution.png)

Na najsilniej wykrytym oknie ataku w `hai-test1` (`ts = 2022-08-12 19:22:26`) największy wkład w błąd rekonstrukcji jednoznacznie wskazuje na pętlę zaworu ciśnienia kotła (`P1_PCV02D`, MSE ≈ `2 854`, następnie `P1_PCV02Z`, MSE ≈ `88`).

### 5.3. Przenośność sprzętowa i reprodukowalność (`infer.py`, 441 okien)

| Środowisko | Czas (cold-start) | ms / 1k okien | Przepustowość | Wykryte anomalie | `max score` | Top-1 tag |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Windows — **RTX 5060 Ti (CUDA 13.2)** | 1.016 s | 2302.98 | 434 win/s | **100** | 45.941715 | `P1_PCV02D` (`2854.24`) |
| Fedora KDE — **RTX 3050 Laptop (CUDA 13.2)** | 0.283 s | 641.79 | 1 558 win/s | **100** | 45.942348 | `P1_PCV02D` |
| Fedora KDE — **Ryzen 5700U (CPU)** | **0.255 s** | **578.53** | **1 729 win/s** | **100** | 45.942287 | `P1_PCV02D` (`2854.28`) |

Wyniki są numerycznie zgodne ($\Delta < 0.0007$). Dla pojedynczej małej paczki (`441` okien) inferencja na CPU jest szybsza niż GPU z powodu narzutu inicjalizacji jąder CUDA. W trybie ciągłym na dużych wsadach (`284 282` okien, `batch = 1024`) RTX 5060 Ti osiąga **`31.95 ms/1k` (~31 300 okien/s)**.

### 5.4. Wnioski końcowe i ograniczenia
1. **Rzetelna ewaluacja weryfikuje rzeczywistą przewagę modeli głębokich:** bez *point-adjustment* liniowy model `PCA` osiąga najlepszy wynik globalny (`PR-AUC = 0.3507`, `F1 = 0.4156`, przy czym bez­nadzorowy próg `q = 0.999` osiąga `98.6%` wartości `oracleF1`). Potwierdza to aktualną literaturę dotyczącą `HAI 23.05`. Z kolei `LSTM-AE` uzyskuje najwyższe `oracleF1` (`0.4273`), a `LSTM-VAE` daje prawie identyczne `ROC-AUC` (`0.7005`), bardzo wysoki kontrast na krytycznych atakach oraz naturalną przestrzeń ukrytą.
2. **Konieczność architektury hybrydowej w ICS:** statystyczne modele uczone wyłącznie na normie nie wykryją zmian w tagach stałych podczas treningu (`P2_Emerg`, `P2_OnOff`), które w `test2` wykazały `Precision = 1.0000`. W środowisku produkcyjnym warstwa ML powinna współistnieć z deterministycznymi regułami bezpieczeństwa (*interlock monitoring*).
3. **Kierunki rozwoju:** normalizacja błędu osobno na kanał lub adaptacyjne progi reżimowe (redukcja luki `train` → `val` spowodowanej niestacjonarnością) oraz eksport modelu do ONNX Runtime w celu wdrożenia na bramkach brzegowych PLC.