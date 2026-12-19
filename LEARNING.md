# LEARNING.md — Self-Monitoring Stock Forecast Pipeline

A running notebook: for each stage, what it does, the key ideas in plain words, and likely
interview questions with short answers.

---

## Stage 0 — Setup

### What it does
| Piece | File | Job |
|---|---|---|
| Typed config | `configs/base.yaml` + `src/config.py` | One place for every setting, checked by pydantic at start-up |
| Config fingerprint | `config_hash()` | SHA-256 of the validated settings; logged with every model run |
| Pinned environment | `requirements.txt`, `.venv/` | Same package versions on every machine → same results |
| Task runner | `tasks.py` | Same commands on Windows, Linux and CI: `python tasks.py test` |
| Synthetic market | `src/synthetic.py` | Fake data in the real schema, so tests run offline in seconds |
| Defect injector | `inject_defects()` | Breaks the data on purpose to prove each validation rule works |

### Key ideas in plain words
- **Config as code, validated.** A plain YAML dict accepts anything. A pydantic schema turns
  a typo (`embargo_monts`) or an impossible value (PSI "moderate" above "major") into an
  error *before* any work starts, instead of a silent default that corrupts a backtest.
- **Cross-field rules.** Some mistakes only show when two settings meet. Example check:
  `months(data.start → replay.first_month) ≥ 12 warm-up + 36 train + 12 validation + 2 × (embargo + horizon)`.
- **Fingerprints for reproducibility.**
  `config_hash = SHA-256( JSON of validated config, keys sorted )`.
  Sorting keys means comments, spacing or key order in the YAML do not change the hash; only a real setting does.
  Later stages log it next to the data snapshot hash and the git commit, so any number can be traced back to *exactly* what produced it.
- **Pinned versions.** `pandas==2.2.3`, not `pandas>=2`. A library upgrade can change a default
  (e.g. how ranks treat ties) and silently change results.
- **Synthetic data for tests.** Unit tests must be fast, offline and deterministic. Real
  market data is none of these. The fake market has the same file schema, a weak *planted*
  signal (so a model can find something), an optional *regime shift* (so drift alarms can
  fire) and *injectable defects* (so each data check can be shown to catch its problem).

### Likely interview questions
1. **Why validate the config with a schema instead of reading a dict?**
   Fail fast. A typo or a bad value is caught at start-up with a clear message, not hours
   later as a silent wrong default. The schema also documents every setting and its allowed range.
2. **How do you make an ML experiment reproducible?**
   Fix four things and record them: code (git commit), config (config hash), data (snapshot
   hash), environment (pinned versions). Plus fixed random seeds and a fixed thread count for
   tree libraries (parallel float sums can change with the thread count).
3. **Why test on synthetic data rather than real data?**
   Tests must be fast, offline and stable. With synthetic data you also *know the truth*: you
   planted the signal, the drift and the defects, so you can check the pipeline finds them.
   Real data is used for the actual experiment, not for unit tests.
4. **Why a Python task runner instead of a Makefile?**
   `make` is not standard on Windows. A small Python script runs the same commands on a
   Windows laptop and on the Linux CI runner.
5. **What goes in `.gitignore` for an ML project, and why?**
   The virtual environment, raw/derived data, MLflow's database and artifacts, and model
   binaries. They are large and can be regenerated. Git should hold code, config and docs; data is versioned
   by our own snapshot hashes (Stage 1).

---

## Stage 1 — Data ingestion, validation and versioning

### What it does
```
raw cache (data/raw) → long tables → cut at as_of t → 7 named checks → snapshot (objects + manifest)
```
| Piece | File | Job |
|---|---|---|
| Cache seeding / download | `src/ingest.py` | Copy cached files (read-only on the source) or download only what is missing |
| Point-in-time cut | `cut_as_of()` | Keep prices dated ≤ t, and macro values whose *publication* date (obs + 1 business day) ≤ t |
| Validation | `src/data_checks.py` | 7 named rules, each critical (stop) or warning (log and continue) |
| Versioning | `src/snapshot.py` | Content-addressed objects + one manifest per month-end; tamper detection on load |

### Key ideas in plain words
- **Raw cache vs snapshot.** The raw cache is a landing zone that can change: a refresh
  re-downloads, and Yahoo re-adjusts old prices after dividends. A snapshot never changes.
  Every later stage reads snapshots only, so a result always points at fixed data.
- **Point in time.** A snapshot at t must hold only what you could have known at t. Prices close at t, so they are
  in. A FRED value *dated* t is published on t+1, so it is **not** in the snapshot at t.
  That is why the 2026-11-30 snapshot's macro data ends on 2026-11-27 (the previous business day).
- **Named rules with severities.** "Data bad" is useless at 3 a.m. "`prices_positive` FAILED:
  T01 2015-11-26 close=-1.0" tells you exactly where to look. Critical failures stop the pipeline,
  because training on broken data is worse than not training. Warnings are kept in the manifest.
- **Content addressing** (the idea behind git, DVC and lakeFS). Each monthly partition is stored once, under a name equal to the SHA-256 of its data:
  | Hash | Formula |
  |---|---|
  | partition | `SHA-256(rows sorted, fixed column order, raw values)` = the file name |
  | snapshot | `content_hash = SHA-256(sorted lines "table|month|partition_hash")` |
  It gives three things. **Dedup**: 107 monthly snapshots take 7.5 MB of objects instead of ~750 MB of full copies.
  **Immutability**: a changed month gets a *new* object, so old snapshots still load exactly.
  **Integrity**: on load every object is re-hashed, and an edited file no longer matches its name.
- **Hash the data, not the file.** Parquet bytes can change with a library upgrade even when the
  numbers do not. Hashing sorted raw values means only a real data change changes the hash.

### What the real run showed
- 107 files copied from the earlier project (102 stocks + SPY + 4 FRED series).
- 2026-11-30 snapshot: 429,292 price rows and 17,967 macro rows in 418 partitions. Rerunning gives the same `content_hash`
  and writes 0 new objects.
- 6/7 rules pass. `no_stale_prices` **warns**: CHTR closed at 29.70 for 5 days from 2010-02-18,
  just after Charter left bankruptcy and traded thinly. This is a real finding, not a planted one.
- Because the checks cover the full history up to t, that 2010 warning appears in every snapshot.

### Likely interview questions
1. **Why version data at all, if you have the code in git?**
   The same code on different data gives different models. To reproduce or debug a model you need
   the exact data it saw. Price history even changes after the fact (dividend re-adjustments), so
   "re-download it" does not reproduce the past.
2. **How does your snapshot hash stay stable?**
   It hashes the *data*, not the file: rows sorted, columns in a fixed order, values as raw bytes,
   one canonical NaN. Same input gives the same hash whatever the row order or parquet version. One changed price
   gives a new hash (both are tested).
3. **What is point-in-time correctness and where can it break?**
   Using only what was known at the decision time. Classic breaks are macro data used on its
   observation date instead of its publication date, revised data, and survivorship (today's index members).
   We handle the first in `cut_as_of`. Survivorship is a known limitation.
4. **Critical vs warning: how do you decide?**
   Critical means the data is *wrong*, and using it gives wrong numbers (negative price, duplicate rows,
   missing benchmark). Warning means the data is *suspicious* but may be real (5 identical closes on a
   thin trading day). Stopping on every oddity causes alert fatigue and missed runs.
5. **Why not just store a full copy per month?**
   It would be ~750 MB of almost-identical files. Content addressing stores each unchanged month once,
   keeps old snapshots reproducible after a refresh, and detects corruption for free.

---

## Stage 2 — Point-in-time feature store

### What it does
```
snapshot t → wide daily tables → 17 features at month-end t → rank technicals → features/<t>.parquet
                               → label for t-1 (now known)                    → labels/<t-1>.parquet
```
| Piece | File | Job |
|---|---|---|
| Wide tables | `src/dataset.py` | Prices on the SPY calendar (gaps ≤ 5 days forward-filled), macro lagged 1 business day + forward-filled |
| Features | `src/features.py` | 11 technical (ranked to [-0.5, 0.5]) + 6 macro (raw units) + readable `raw_*` copies + provenance dates |
| Labels | `src/labels.py` | next-month return minus SPY's, with `label_known_at` = month-end t+1 |
| Store | `src/feature_store.py` | one parquet per month, `index.csv` with hashes, three modes: backfill, live, verify |

### Key ideas in plain words
- **Feature store.** A shelf of ready-made model inputs, one file per month, each row stamped with
  `as_of` (the forecast date), `macro_asof` (newest FRED date used) and the snapshot it came from.
  Training (Stage 3), monitoring (Stage 4) and serving (Stage 6) all read the *same* files, so
  the model is never trained on one definition and served another ("training/serving skew").
- **Point in time = only backward-looking operations.** `rolling`, `shift(+k)`, `ewm`, forward-fill
  and the 1-day macro lag all look back. The only forward look is the *label*, and it is stored apart.
- **Truncation test.**
  `features(all data)[t] == features(data with every row after t deleted)[t]`, **exactly**.
  If any feature used the future, deleting the future would change it. A *canary* test does the opposite: change data **at**
  t and the features must move, which proves the comparison is not empty.
- **Leakage can hide in the universe, not only in features.** The old project kept a stock if its
  *whole* history was ≥ 24 months, and that history runs to 2026. The new rule is point in time:
  `in universe at t ⇔ price at t AND first price ≤ t − 12 months`.
  PLTR (listed 2020-09-30) enters on 2021-09-30.
- **Labels apart from features.** The label for t only exists at t+1. Readers call
  `read_labels(known_by=t)`, which can only return labels with `label_known_at ≤ t` (months up to t−1).
- **Fast backfill, strict verification.** All 191 months are built in one pass from the latest snapshot (14 s).
  Then 12 sample months are rebuilt from *their own* snapshot, and all 24 files are bit-identical. That is
  the truncation test on real data, and it justifies the shortcut.
- **`feature_version`** = SHA-256 of the feature code and its settings. If a definition changes, the
  index shows which stored months were built with the old one.

### What the real run showed
- 191 feature months (2011-01 → 2026-11), 190 label months (to 2026-10), 19,067 rows, 94–102 stocks per month, 0 missing values.
- Label (excess return vs SPY): mean +0.0027, std 0.0698, 10th/90th percentile −0.072 / +0.078.
  Monthly stock-specific moves of about ±7% are large compared with any signal we can expect to find.
- Truncation check on real snapshots: 24/24 files identical, max abs difference 0.0.

### Likely interview questions
1. **What is a point-in-time feature store and why do you need one?**
   It stores each feature as it was knowable on each date, with the as-of date on every row. Without it, backtests
   silently use revised or future data and look better than live trading ever will. It also keeps training and serving on
   one definition.
2. **How do you *prove* there is no look-ahead?**
   Truncation test: delete all data after t, rebuild t, and require exact equality. Add a canary (changing data at t
   *does* change features) so the test cannot pass vacuously. We ran it on synthetic data in CI and on 12 real
   snapshots.
3. **Give an example of subtle leakage you found.**
   Universe selection by total history length uses future knowledge (a stock "will survive 2 more years").
   We replaced it with seasoning measured at t. Another is macro data used on its observation date instead of its
   publication date, so FRED values are lagged one business day.
4. **Why rank the technical features but not the macro ones?**
   Ranks within a month are stable across regimes and robust to outliers. Macro values are identical
   for every stock on a date, so ranking them would make them all 0. Kept raw, they tell a tree model which
   regime it is in.
5. **Why store labels separately with `label_known_at`?**
   It makes the timing rule enforceable by the reader. Monitoring or retraining at month t cannot accidentally see a
   label that only becomes known at t+1.

---

## Stage 3 — Training, MLflow tracking and the model registry

### What it does
One **training round** at decision date t (Stage 5 calls the same function at every retrain):
| Step | Data used | Purpose |
|---|---|---|
| 1. fit candidates | selection-fit months (≤ validation start − 2) | |
| 2. score on validation | the 12 months ending at t−2 | **choose** the model (best mean rank IC) |
| 3. refit all candidates | final fit = everything ≤ t−2 | the model actually used |
| 4. score on test | the feature months from t to the next round | **report only**, never used to choose |
| 5. log to MLflow | parent run + one child per model | lineage, metrics, model files |

| File | Job |
|---|---|
| `src/splits.py` | month windows + `check_round()` (embargo, order, no unknown labels) |
| `src/models.py` | ridge, lightgbm, xgboost, random_forest, momentum baseline (seed 42, fixed threads) |
| `src/metrics.py` | rank IC per month, its mean, t-stat, hit rate; MAE |
| `src/tracking.py` | MLflow on SQLite, git commit, `train_data_hash` |
| `src/registry.py` | register versions, `@champion` / `@challenger` aliases, load by alias |
| `src/train.py` | rounds, yearly walk-forward, live round, CLI |

### Key ideas in plain words
- **Three kinds of months.** *Train* teaches the model, *validation* picks the model, and *test* grades the pick.
  If you pick using test months, the test score is no longer a fair grade: you have tuned to the exam.
  A test proves it: scramble every test label, and the choice and validation scores stay identical.
- **Embargo.** One month is dropped before validation and before the decision date, because the row
  dated q has the return of month q+1 as its label while row q+1 has that same return inside `mom_1m`.
- **Rank IC** = Spearman correlation(forecast, realised excess return) across stocks, per month.
  `t-stat = mean / (std / √n_months)`; roughly |t| > 2 means "probably not luck".
- **Experiment tracking = lineage.** Every run stores the code (git commit), config (`config_hash`), data
  (`train_data_hash` = SHA-256 of the exact feature and label files, plus the source snapshot), parameters, metrics and the model file.
  Any number in a report can be traced to what produced it.
- **Registry + aliases.** Versions are immutable model files. An alias is a movable pointer:
  `models:/stock_excess_return@champion`. Serving asks for the alias, so promotion means moving a
  pointer, not redeploying code. In Stage 3 a new best only becomes `@challenger`; replacing the champion
  needs the Stage 5 rule (beat it by a margin on recent months).
- **Reproducibility details that bite.** sklearn's random forest adds tree outputs from parallel threads
  in a random order, so we predict with one thread to get bit-identical results. MLflow 3's default
  model format (skops) refuses numpy dtypes, so models are saved with cloudpickle. That is safe here because we
  only load our own files, but pickle can run code, so never load untrusted pickles.

### What the real run showed (out-of-sample test months 2018-01 → 2026-10, n = 106)
| Forecast | mean rank IC | t-stat |
|---|---|---|
| ridge (always) | +0.0251 | +1.07 |
| lightgbm (always) | −0.0023 | −0.12 |
| xgboost (always) | −0.0265 | −1.37 |
| random_forest (always) | +0.0001 | +0.01 |
| momentum baseline | +0.0042 | +0.18 |
| **selected by validation** | **+0.0047** | **+0.21** |

**Plain verdict:** no forecast is statistically different from zero (all |t| < 2). Validation-based
selection did **not** help. The model that won on validation often lost on the next year's test (for example,
LightGBM won validation for 2023 at −0.039 and scored −0.061 on test). Monthly IC is very noisy (std ≈ 0.20–0.24),
so 12 validation months are too few to separate models whose true ICs differ by about 0.02.
The live round (2026-11-30) chose LightGBM with a validation IC of only +0.0067 (t = 0.10). It is the registered champion,
and the registry notes say plainly that it barely beats the baseline (+0.0054). This weak signal is the honest starting point for
the MLOps experiment: Stage 5 asks whether *when* you retrain matters, not whether the model is good.

### Likely interview questions
1. **Why a validation window *before* the test period instead of picking the best test score?**
   Choosing on test leaks the test into the decision, and the reported score becomes optimistic. Validation
   chooses; test only grades. We prove it with a scramble test on the test labels.
2. **What do you log for every training run, and why?**
   Params, metrics, the model file, and lineage: git commit, config hash, data hash, snapshot. Then any model can be
   reproduced, compared or rolled back, and any result can be audited.
3. **What is the difference between a model version and an alias?**
   A version is an immutable registered model file. An alias (`@champion`) is a pointer you can move.
   Serving resolves the alias at load time, so promotion and rollback need no code change.
4. **Your selected model's out-of-sample IC is ~0. Is the pipeline broken?**
   No. Monthly cross-sectional returns of ~100 large caps are extremely hard to predict, and the IC noise (std ≈ 0.2
   per month) swamps small differences. The value of this project is the *process*: honest splits, lineage, monitoring and
   controlled promotion. Reporting the weak result plainly is part of that.
5. **How did you make training deterministic?**
   Fixed seeds (42), fixed thread counts (LightGBM `deterministic=True`, num_threads 4), single-threaded
   random-forest prediction, and pinned library versions. Tests assert bit-identical predictions on refits.

---

## Stage 4 — Monitoring: drift, accuracy, data quality, alerts

### What it does
For a deployed model, at each month-end t, using **only what is known at t**:
| Question | Check | Feeds |
|---|---|---|
| Did the model's inputs move? | 6 macro inputs: KS test, last 12 month-ends vs the training months | **drift trigger** (≥ 2 major) |
| Did the market look different? | 11 raw technicals (`raw_*`): PSI + KS, month t's ~100 stocks vs all training rows | info alerts (context) |
| Did the forecasts move? | PSI + KS of month t's forecasts vs forecasts on the last 12 training months | warning alerts |
| Is the model still right? | rolling rank IC over 6 / 12 live months whose labels are known at t | **IC trigger** (IC6 < 0 for 3 months in a row) |
| Is the data healthy? | 6 named rules: features present, feature_version match, ≥ 50 stocks, NaN share, macro freshness, snapshot status | critical = do not score |

| File | Job |
|---|---|
| `src/drift.py` | PSI, KS, the macro rule, bands |
| `src/monitor.py` | reference, one month (`monitor_month`), many months, signals, alerts, files, chart, MLflow run, CLI |

Outputs go to `reports/monitoring/<model>/`: `history.csv` (one row per month), `drift_detail.csv`, `data_quality.csv`,
`alerts.csv`, `meta.json` and `monitor.png`. There is also an MLflow run (`kind=monitor`) whose per-month metrics use the month as the step.

### Key ideas in plain words
- **PSI** = Σ (now% − then%) · ln(now% / then%) over 10 bins cut at the training deciles. Below 0.10 is stable; above 0.25 is major.
- **PSI needs a big sample.** Two samples from the *same* distribution still give PSI ≈ (bins − 1) / n. With 100 stocks
  that is ≈ 0.09, which is fine. With 12 monthly macro values it is ≈ 0.75, which would be "major" every month for no reason. So the macro inputs use
  the **KS test** instead. A test (`test_psi_noise_floor_depends_on_sample_size`) shows this.
- **Ranked inputs cannot drift.** Each month the 11 technical inputs are ranks spread evenly from −0.5 to +0.5.
  This makes the model robust to scale changes, but it also means a "feature drift" alarm on them would be meaningless. We watch
  the raw values as *context*, and let accuracy (IC) catch the case where the rank → return relationship itself changes
  (concept drift).
- **No leakage in the IC.** The label for feature month m is known at month-end m+1. At t the monitor reads only
  `label_known_at ≤ t`. A test fills every unknown label and every future feature with garbage and checks the row for t is
  bit-identical. A control test flips the label of month t−1, which *is* known, and checks that the IC changes. Spot check on real data:
  IC6 recomputed independently with `scipy.stats.spearmanr` matches `history.csv` exactly at 2020-04, 2023-06 and 2026-11.
- **Signals, not decisions.** The monitor only says "a retrain is suggested". Stage 5 applies the schedule, the
  cooldown, and the champion-vs-challenger promotion rule.

### What the real run showed (2018-01-31 LightGBM, never retrained, 107 months 2018-01 → 2026-11)
| | months |
|---|---|
| IC trigger (IC6 < 0 for 3 months running) | 39 (first 2018-11) |
| **drift trigger (≥ 2 macro inputs major)** | **107 of 107** (first 2018-01, the very first month) |
| forecast PSI > 0.25 | 37 (month-1 baseline 0.114, median 0.172) |
| data-quality warnings | 107 (every snapshot carries the known CHTR stale-price warning from Stage 1) |

Months each macro input was major: term_spread 99, credit_spread 94, dgs10 87, vix 43, dgs10_chg_3m 20, vix_chg_1m 0.

**Plain verdict:** the macro drift trigger as designed is **not informative**. It fires every month, including for
the champion trained only 2 months earlier (3 of 6 macro inputs major at 2026-11-30). The reason is that rates, the term spread and the
credit spread are *levels* that wander for years (non-stationary). A 12-month slice of a wandering series almost never looks
like a 7- or 15-year pool, and KS is over-confident on autocorrelated data. On the synthetic market, whose macro series
mean-revert quickly, the same rule is silent before the planted shift and fires after it, so the code works but the rule
does not suit real macro levels. The IC trigger is the more useful signal here. The data-quality warning repeats every month,
which is a small example of **alert fatigue**: a known, accepted warning should be acknowledged and suppressed, not re-sent.
Thresholds were **not** tuned after seeing these results. Changing the rule is a decision for Stage 5.

### Likely interview questions
1. **What is the difference between data drift and concept drift, and how do you detect each?**
   Data (covariate) drift: the inputs' distribution moves (PSI/KS against the training data). Concept drift: the input → target
   relationship changes. It is invisible in the inputs and shows up as falling accuracy, so you track rolling IC using only labels that are already known.
2. **Why not compute PSI on every feature?**
   PSI is biased upward in small samples (≈ (bins − 1) / n with no drift), so for one-value-per-month series it cries wolf. And
   on rank-transformed features it is zero by construction. Pick the test to suit the sample size and the transformation.
3. **How do you make sure monitoring doesn't leak future labels?**
   Every label carries `label_known_at`. The monitor filters `≤ t`, and a test injects garbage into everything not yet known and
   asserts the output is identical. A control test proves the test would catch it.
4. **Your drift trigger fired every month. What would you do?**
   Treat it as a broken alert. Find the cause (non-stationary macro levels, autocorrelation) and fix the *statistic* rather than the
   threshold. Options: test changes instead of levels, compare against a recent window, use a z-score band, or let accuracy
   decay drive retraining. Then validate the new rule out of sample, never on the same period it was tuned on.
5. **What happens when a data-quality check fails?**
   Warning: log it and alert, and still score. Critical (wrong feature version, too few stocks, missing file): the month is not
   scored and the previous forecasts stand. A model must never silently score features built by a different definition.

### Updated in Stage 5 (2026-12-19): the macro rule is now a z-score band
`z = (average of the last 12 month-ends − training average) / training std`; a macro input is major if |z| > 2. KS is still reported.
| | KS rule (Stage 4, above) | z rule (now) |
|---|---|---|
| 2018 model: months with the drift trigger | 107 of 107 (from 2018-01) | 58 of 107 (from 2018-09) |
| Champion at 2026-11-30: major macro inputs | 3 of 6 | 0 of 6 |

The z rule asks a more useful question: "is the model now working far outside the range it was trained on?"
**Honesty note:** the rule was changed before any policy return had been computed, but after seeing how often the KS
rule fired over 2018–2026. So Stage 5 is not a fully untouched test of policy C.

---

## Stage 5 — Replay: does *when* you retrain matter?

### What it does
Replays 2018-01 → 2026-11 month by month, as if live, under different retraining policies. All start from the same model.
| Policy | Retrains |
|---|---|
| A | never |
| B | every 12 months |
| C | when the Stage 4 monitor signals (drift or IC), at most once every 6 months |
| B* (reference) | every 12 months and always switches to the new model (the Stage 3 walk-forward) |

Each month: monitor the champion → maybe train a challenger → maybe promote it → score → long the top 10%, short the bottom 10%.

| File | Job |
|---|---|
| `src/replay.py` | policies, promotion rule, portfolio and costs, statistics, chart, MLflow run, CLI |
| `reports/replay/` | `months.csv`, `decisions.csv`, `summary.csv`, `paired.csv`, `meta.json`, `replay.png` |

### Key ideas in plain words
- **Champion / challenger.** A retrained model is only a *candidate*. It replaces the champion if its mean rank IC is at least 0.01
  higher on recent months that **neither model was trained on**. Comparing on months the champion had trained on would
  favour the champion.
- **Cooldown.** After a retrain attempt, policy C waits 6 months, so one long alarm does not cause a retrain every month.
- **Costs.** `turnover = Σ |new weight − old weight|`, `cost = turnover × 0.10%`. Opening the book costs 0.20%; a full flip costs 0.40%.
- **Paired test.** B and C trade the same months, so compare them month by month: `d = C − B`, `t = mean(d) / (std(d) / √n)`.
  This removes the market noise they share, which makes it a sharper test than comparing two averages.
- **No leakage.** The return of month t is the *outcome* of the decision at t, never an input to it. The test replaces everything after
  t with garbage and checks that every decision and every position up to t is identical.

### What the real run showed (106 months with known outcomes, 17 training rounds)
| Policy | mean rank IC (t) | net return / year | net t-stat | Sharpe | worst drawdown | retrains → promotions |
|---|---|---|---|---|---|---|
| A never | −0.0098 (−0.61) | −0.3% | −0.05 | −0.02 | −63 pts | 0 |
| B every 12 months | +0.0084 (+0.39) | +10.9% | +1.44 | +0.48 | −41 pts | 8 → 4 |
| C on signal | +0.0064 (+0.29) | +7.4% | +0.86 | +0.29 | −44 pts | 8 → 4 |
| B* always switch | +0.0047 (+0.21) | +5.1% | +0.64 | +0.22 | −61 pts | 8 → 8 |

| Paired, net return per month | mean difference | t |
|---|---|---|
| **C − B** | −0.30% | **−0.63** |
| C − A | +0.64% | +0.80 |
| B − A | +0.94% | +1.28 |
| B − B* | +0.48% | +1.45 |

**Plain verdict:** nothing here is statistically significant (every |t| < 2).
- Drift-triggered retraining did **not** beat a simple yearly schedule. Its point estimate is lower, for the same number of retrains (8).
- Both retraining policies ended above "never retrain", and the promotion gate ended above "always switch". These are the
  directions you would hope for, but 106 noisy months cannot separate them from luck.
- One month (2023-04, when C held PLTR, +89% vs SPY) gives 30 of C's 65 points of total return.

**Do not read these as achievable returns.** The stock list is *today's* S&P 100, so past winners are in it by construction
(survivorship bias). Short-borrow fees and market impact are ignored, and weights are not drifted within the month. Returns
are summed, not compounded. The comparison *between* policies is fairer than any single return, since all share the same list.

### Likely interview questions
1. **Did drift-triggered retraining help?**
   No evidence that it did. C − B is −0.30% a month with t = −0.63. I would run the simple schedule, and keep the monitor for
   alerts, because it is easier to operate and nothing shows the trigger adds value.
2. **How do you compare a new model with the live one fairly?**
   On the same recent months, all after both models' training data ends, with a minimum margin and a minimum number of months.
3. **What bias is left in your promotion rule?**
   The challenger was picked as the best of 4 on those same validation months, so its IC is optimistic. The margin only partly
   offsets this. A cleaner design is a shadow period: run the challenger live without trading it, then compare.
4. **Policy B earned 11% a year. Would you trade it?**
   No. Its t-stat is 1.44, its rank IC is close to zero, the stock list has survivorship bias, and a few months drive the result.
5. **How do you know the replay does not cheat?**
   Labels carry the date they became known, each round trains only on labels known at t, and a garbage-injection test proves later data
   cannot change earlier decisions. Two results also cross-check: policy A matches the stored 2018 model, and B* matches the Stage 3 walk-forward.

---

## Stage 6 — Serving and packaging

### What it does
| Piece | Command | What you get |
|---|---|---|
| Batch scoring | `tasks.py score --date 2026-11-30` | `reports/forecasts/2026-11-30_v1.csv` + a `.json` with the lineage |
| API | `tasks.py serve` | `/health`, `/model-info`, `/predict` on http://127.0.0.1:8000 (try `/docs`) |
| Promotion | `tasks.py promote` (`--yes` to act) | moves `@champion` when the rule agrees and you confirm |
| Model card | `tasks.py model-card` | `models/MODEL_CARD.md`, every number read by code |
| Docker (optional) | `tasks.py export`, then `docker build` / `docker run` | the same API in a container |

| File | Job |
|---|---|
| `src/serving.py` | the shared core: find the champion, read features, check data quality, forecast, explain |
| `src/score.py`, `src/api.py` | two thin front ends over that core |
| `src/promotion.py` | the promotion rule (moved here from the replay) and the confirm step |
| `src/export.py`, `Dockerfile` | the portable bundle and the image |

### Key ideas in plain words
- **Load by alias.** The API asks "who is `@champion` now?" on every request and reloads only if the version changed.
  Promoting a model is moving a pointer: no code change, no restart. A test moves the alias while the API is running.
- **No training/serving skew.** Skew means live features are computed differently from training features. Here the
  API reads the *same feature files* training used, and refuses to answer if their `feature_version` is not the model's.
- **Refusing is a valid answer.** A critical data-quality failure returns 503 instead of a forecast that looks fine but is wrong.
- **Honest labels.** Each forecast says `live`, `gap` or `in_sample`. Asking the 2026 model about March 2020 works, but the
  answer is marked `in_sample`: the model was trained on that month's outcome.
- **Explaining one forecast.** Swap one input for its training average and see how far the forecast moves. It works for any
  model. The effects do not add up exactly, because inputs interact.
- **The rule advises, a person confirms.** Live training stores the verdict on the challenger. `promote --yes` refuses if the verdict
  is "keep", missing, or was made against an older champion. The last case matters: "better than v1" says nothing about v3.
- **Why a bundle for Docker.** MLflow's database stores full Windows paths (`file:///D:/...`), which do not exist inside a Linux
  container. The bundle uses relative paths and is mounted read-only, so the image contains no data and no model.

### What the real run showed
- All 102 stocks: the API, the CSV and calling the model directly agree (largest difference 1e-16). The bundle gives the identical answer.
- For AAPL at 2026-11-30 the three inputs with the largest effect are all **macro** (10-year yield, credit spread, term spread).
  Macro inputs are the same for every stock, so they mostly move all forecasts together: 101 of 102 forecasts are positive.
  Use the ranking, not the level.
- `promote` refuses today's challenger (v2): it was registered before verdicts existed.
- The model card states the weak point itself: validation IC +0.0067 (t = 0.10), no demonstrated skill. It also warns that this champion was
  trained with uncommitted code, so its git commit does not fully describe it. Next time, commit first and then train.

### Likely interview questions
1. **How do you deploy a new model with no downtime?**
   Register it, move the alias, and the service picks it up on the next request. Rollback is the same move backwards
   (`promote --version 1 --yes`).
2. **What is training/serving skew and how did you prevent it?**
   Features computed differently in production than in training. One feature store feeds both, and the feature
   definition is hashed, so a mismatch blocks the forecast.
3. **Why not promote automatically?**
   The rule rests on at most 12 noisy months. A person checks it, and the decision is recorded with who was replaced, when, and whether
   it was the rule or a manual override. With more evidence this could be automated.
4. **What would you add before exposing this API to other teams?**
   A login, rate limits, HTTPS, request logging, latency and error monitoring, and a shared MLflow server instead of a local file.
5. **What belongs in a model card?**
   What the model is for and not for, the data it saw, its results with uncertainty, its limits, and its lineage. Generate it, so
   that it cannot drift away from the model it describes.
