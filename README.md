# Telco Churn

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

A short description of the project.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for
│                         telco_churn and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── telco_churn   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes telco_churn a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling
    │   ├── __init__.py
    │   ├── predict.py          <- Code to run model inference with trained models
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------


## Setup and data inspection

This project inspects a telecom customer snapshot before building a model
to predict customer churn.

### Install the environment

Install Python 3.12 and uv, then run from the project directory:

```powershell
uv sync --locked
```

### Obtain the dataset

Download the [original CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv)
and save it as `data/raw/telco.csv`. Keep the original file unchanged.

Expected SHA-256:

```text
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

Verify the local file:

```powershell
uv run python -m telco_churn.scripts.hash_data
```

### Run the inspection

```powershell
uv run python -m telco_churn.scripts.inspect_data
```

The script saves `reports/data_overview.json`, containing dataset dimensions,
column types, target counts and proportions, duplicate customer-ID count,
missing and blank-value counts, source hash, and Python/pandas versions.

The raw CSV and local environment are excluded from Git.

## TP02 milestone 1: first model

Install the locked environment as above, then run:

```powershell
uv run python -m telco_churn.scripts.first_model
```

The script uses only `tenure` and `MonthlyCharges` to train logistic regression
and a `DummyClassifier(strategy="most_frequent")`. Both fit on training data.
`customerID` identifies customers and checks split separation; `Churn` is the
target, with **Yes = 1 (positive)** and No = 0. Neither is an input feature.

Two stratified splits with seed 42 allocate 4,225 training, 1,409 validation
and 1,409 test customers (approximately 60/20/20). The script saves customer
allocations in `reports/customer_splits.csv` for reuse in later milestones.
Keep the source CSV, seed and allocations fixed. The test set is reserved;
only validation results may guide model selection.

Validation results on the original CSV:

| Model | Accuracy | Actual No: predicted No / Yes | Actual Yes: predicted No / Yes |
|---|---:|---|---|
| Majority baseline | 0.7346 | 1035 / 0 | 374 / 0 |
| Logistic regression | 0.7828 | 950 / 85 | 221 / 153 |

Confusion matrices use actual classes as rows and predicted classes as columns,
both ordered `[No (0), Yes (1)]`. Always predicting No reaches 73.46% accuracy
while missing every churner. The learned model catches 153 of 374 churners,
so accuracy alone is insufficient to describe its usefulness.

`reports/first_model_metrics.json` records accuracy, labeled confusion matrices,
seed and split sizes. `reports/first_model_validation_predictions.csv`
contains customer IDs, actual labels and both models' validation predictions.
The original CSV remains unchanged. This milestone requires complete numeric
values in its two inputs; preprocessing and the larger feature set come next.

## TP02 milestone 2: preprocessing pipeline

Milestone 1 must have produced `reports/customer_splits.csv`. Then run:

```powershell
uv run python -m telco_churn.scripts.train_pipeline
```

One `fit` call trains the preprocessing and a logistic regression on training
customers only. Validation reuses the fitted transformations. The test set stays
reserved. Pass inputs through `parse_features`, then to the pipeline:

| Column | Input type | Preprocessing |
|---|---|---|
| `tenure`, `MonthlyCharges`, `TotalCharges` | number, or numeric text | Median imputation, then `StandardScaler` |
| `Contract`, `InternetService`, `PaymentMethod` | text | Missing becomes `"missing"`, then `OneHotEncoder(handle_unknown="ignore")` |

`parse_features` learns nothing from the data, and inference must apply the same
rules:

- **Blank `TotalCharges`:** whitespace-only values become missing.
- **Malformed numbers:** any other non-numeric text raises a `ValueError`.
- **Missing required column:** raises an error instead of predicting.
- **Missing or unseen category:** encodes as all zeros for that feature. The model
  still returns a prediction, which is not evidence that it is reliable for that
  customer.

The 11 blank `TotalCharges` values all belong to customers with `tenure` 0, 7 of
them in training. Median imputation gives them the training median of 1373.625,
far above what a new customer has been charged. This is a known simplification.

Validation results on the original CSV (Churn = Yes is positive; rows are actual
and columns are predicted, ordered `[No, Yes]`):

| Model | Accuracy | Actual No: predicted No / Yes | Actual Yes: predicted No / Yes |
|---|---:|---|---|
| Six-feature logistic regression pipeline | 0.8041 | 935 / 100 | 176 / 198 |

These results differ from milestone 1 because the features and preprocessing
changed, so they do not show that one algorithm is better than another.
`reports/pipeline_metrics.json` records the configuration and metrics, and
`reports/pipeline_validation_predictions.csv` holds the validation predictions.

## TP02 milestone 3: compare models fairly

Run the comparison using the same six features and saved customer allocations:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --compare
```

Without `--compare`, the script still runs the part 2 logistic regression pipeline.
Each comparison candidate gets fresh preprocessing fitted only on training data.
The baseline always predicts the most frequent training class. Logistic regression
provides a simple linear model, a depth-5 decision tree captures nonlinear rules,
and a 100-tree random forest averages trees with depth limited to 8. Seeds are 42;
full parameters and approximate pipeline fit times are recorded in the reports.

The selection rule is fixed before evaluation: highest validation **average precision**
among learned models. This measures churn ranking in an imbalanced dataset using
class-1 probabilities rather than class predictions. Exact ties favor logistic
regression, then the tree, then the forest. Precision, recall and F1 use the same
probability threshold of 0.5, with undefined precision set to zero. The test set
remains reserved. Fit timing is descriptive on this machine.

| Model | Average precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.2654 | 0.0000 | 0.0000 | 0.0000 | 0.7346 |
| Logistic regression | 0.6475 | 0.6644 | 0.5294 | 0.5893 | 0.8041 |
| Decision tree | 0.6173 | 0.6356 | 0.6016 | 0.6181 | 0.8027 |
| Random forest | 0.6643 | 0.6569 | 0.4813 | 0.5556 | 0.7956 |

Random forest is selected by the stated average-precision rule. Its higher ranking
quality does not imply higher recall at threshold 0.5: the decision tree detects
more churners at that threshold. This validation result does not establish that
the small AP difference will hold on unseen data. Comparison with part 1 cannot
isolate an algorithm improvement because the features also changed.

Generated files under `reports/` (ignored by Git):

- `model_comparison.csv`: metrics, confusion matrices, parameters and fit times.
- `model_comparison.json`: results, metric definitions and selection policy.
- `model_comparison_predictions.csv`: validation scores and predictions per model.
- `model_selection.txt`: short validation-only selection decision.

This milestone compares candidates; saving the fitted pipeline belongs to part 4.

## TP02 milestone 4: save and reload the fitted pipeline

Run the comparison, save its fitted winner, and verify inference in a fresh process:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --save
```

This reuses the part 1 customer allocations and fits candidates only on training
data. Validation selects the winner; it is saved directly, without refitting on
validation or evaluating test. The artifact contains fitted imputers, scaler,
encoder and classifier together. Building a pipeline returns an unfitted object;
fitting it changes its state.

The generated bundle is `models/selected_pipeline/` (ignored by Git):

- `pipeline.joblib`: complete fitted prediction pipeline.
- `metadata.json`: source and artifact SHA-256, customer allocations, seed,
  feature roles and parsing policy, preprocessing settings, model parameters,
  validation metrics, selection rule, positive class and threshold, Python/library
  versions and hashes of source code, project configuration and lockfile.
- `customer_splits.csv`: copy of the customer allocations.
- `example_customers.csv`: five validation examples with six features and no labels.
- `original_predictions.csv` and `reloaded_predictions.csv`: reload evidence.

Predict in a separate process using only the artifact and an input feature CSV:

```powershell
uv run python -m telco_churn.scripts.predict_pipeline --artifact models/selected_pipeline/pipeline.joblib --input models/selected_pipeline/example_customers.csv --output reports/new_predictions.csv
```

The inference command does not train, access the original training CSV or require
labels. It applies the shared `parse_features` rules, then calls the loaded
pipeline. Provide all six original columns in the part 2 schema: numeric columns
accept numbers or numeric text and supported missing values; categorical columns
accept text or missing values. Malformed numeric text and absent required columns
fail visibly. Output contains class-1 probabilities (`score`) and predictions
using threshold 0.5 (`predicted`).

The save command checks that original and reloaded class predictions are identical
and probability differences are at most `1e-12` (absolute tolerance; relative
tolerance zero). The check uses the same examples after CSV round-tripping and
records its outcome in metadata. Only load trusted joblib files, which can execute
code when loaded. Recreate the recorded environment with `uv sync --locked`;
loading across library versions is not guaranteed to work. Keep the bundle intact
when sharing it through the course's artifact submission location.

## TP02 milestone 5: focused reliability checks

After saving a trusted artifact with `--save`, run:

```powershell
uv run python -m telco_churn.scripts.check_pipeline
```

The script checks the existing artifact without retraining and prints one PASS per
check. Failures raise an exception and exit unsuccessfully. Evidence is saved in
`reports/reliability_checks.json`:

1. All source customers have exactly one allocation; split IDs are disjoint and
   match the saved metadata.
2. Fitted numeric imputation medians and scaling means match training data.
   Training medians are `[29.0, 70.55, 1373.625]`, whereas full-data medians are
   `[29.0, 70.35, 1397.475]`, ordered tenure, MonthlyCharges, TotalCharges.
3. Prediction leaves imputation, scaling and encoder statistics unchanged.
4. A blank TotalCharges uses the fitted training median and permits prediction.
5. An unseen Contract produces zeros for its one-hot block and permits prediction.
   This supported behavior does not prove reliability for unfamiliar customers.
6. Removing Contract raises a visible KeyError at the parsing boundary.
7. Inference runs in a fresh process with fit calls and training-CSV access blocked.
   Its label-free batch reproduces the original classes exactly and probabilities
   within absolute tolerance `1e-12`, relative tolerance zero.

The test set is not evaluated. Full-data statistics above are diagnostic evidence
only; they do not influence fitting or model selection.

### Peer reproduction (pending)

Ask a classmate to follow this README to reproduce training or load the trusted
artifact bundle, then record their actual feedback below. Automated checks do
not replace this step.

- Reviewer/date: pending
- Command attempted and outcome: pending
- Issue found: pending
- Resolution and successful retry: pending

## TP03 part 2: track one candidate with MLflow

Start the local tracking server in one terminal from the project root and leave it
running:

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Then, in a second terminal, record one existing candidate run:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --track logistic_regression
```

The client uses `http://127.0.0.1:5000` and the `telco-churn-tp03` experiment.
It fits the complete six-feature pipeline only on TP02 training customers and
evaluates only TP02 validation customers. The test set remains unused.

Each tracked run contains estimator parameters, split seed and threshold;
validation average precision, precision, recall, F1, accuracy and fit time; Git
and source/allocation SHA-256 tags; validation confusion-matrix and provenance
JSON artifacts; and training/validation dataset records. The dataset records
describe the data schema and digest; they do not store the full training data.

Open `http://127.0.0.1:5000`, select `telco-churn-tp03`, then open the printed
run ID. Inspect **Parameters**, **Metrics**, **Tags**, **Artifacts**, and
**Inputs**. An experiment groups related runs; a run records one training
execution. The browser UI displays records sent by the training program—it does
not execute model training itself.

`mlflow.db` stores experiments, runs, parameters, metrics, tags and registry
metadata. `mlartifacts/` stores logged files and, later, model artifacts. Both
are local project storage and are intentionally ignored by Git.

## TP03 part 3: compare candidate runs

With the MLflow server still running, create three comparable tracked runs:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --track-all
```

The command tracks logistic regression, a depth-limited decision tree and a
depth-limited random forest. They all use the six TP02 features, the same saved
customer allocation, training-only preprocessing and threshold 0.5. The test
set remains reserved. Select the winner using validation average precision,
which is fixed before comparison and computed from continuous class-1 scores.

In MLflow's **Model training** view, select the three runs and use the comparison
view or inspect their metric columns. Save a screenshot for the TP03 submission.
The command also saves `reports/tp03_candidate_comparison.csv` and
`reports/tp03_candidate_selection.md`, containing run IDs, validation results
and the validation-only decision. A higher result on this single validation
split is not proof of a statistically significant improvement.

## TP03 part 4, step 1: log the selected fitted pipeline

After `--track-all`, log the validation-selected pipeline in its corresponding
MLflow source run:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --log-selected-model
```

Before logging, the command refits the selected configuration only on the fixed
training customers and verifies that its validation metrics reproduce the saved
comparison. It then resumes the selected source run and logs the complete fitted
scikit-learn pipeline as `churn_pipeline`. The model includes the imputer, scaler,
one-hot encoder and random-forest classifier; no test data are used.

The command prints a **source run ID** and a **logged model URI**. They identify
different objects. It also writes `reports/tp03_model_handover.json`; model
registration and the `candidate` alias are the next step.

## TP03 part 4, step 2: register the selected model

Register the logged model and assign its returned version the `candidate` alias:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --register-selected-model
```

The command registers the logged model URI as `telco-churn`, records the actual
version in `reports/tp03_model_handover.json`, then points
`models:/telco-churn@candidate` to that version. The alias is a mutable pointer,
not a copied model or a deployment. In the MLflow **Model training** view, open
the registered model `telco-churn` and confirm its version and `candidate` alias.

## TP03 part 4, step 3: load the alias in a fresh process

Verify the registered alias in a separate Python process:

```powershell
uv run python -m telco_churn.scripts.train_pipeline --verify-registered-model
```

This writes a five-row, label-free feature batch and compares predictions from
the original fitted pipeline with predictions from a child process that loads
`models:/telco-churn@candidate`. Class predictions must match exactly; class-1
probabilities use absolute tolerance `1e-12` and relative tolerance zero.

For inference alone, without refitting or reading training data, use:

```powershell
uv run python -m telco_churn.scripts.predict_registered_model --input reports/tp03_inference_examples.csv --output reports/tp03_alias_predictions.csv
```

The input CSV must contain the six documented, unencoded columns and no `Churn`
or `customerID`. The script calls `parse_features` for the same numeric parsing
rules as TP02, then loads the alias and predicts. An already-loaded Python model
does not change when the alias later moves; load it again to resolve the new alias
target.

## TP03 part 5: restart and verify persistence

In the terminal running the MLflow server, press `Ctrl+C`. Do not delete
`mlflow.db` or `mlartifacts/`. From the same project root, start the server again:

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

In a second terminal, verify persistence and inference after the restart:

```powershell
uv run python -m telco_churn.scripts.verify_mlflow_persistence --after-restart
```

The command checks that `telco-churn-tp03`, the selected source run,
`telco-churn` version 1 and alias `candidate` remain available. It loads the alias
in a fresh inference process and compares the predictions with the recorded
original predictions. Evidence is saved in `reports/tp03_persistence_check.json`.
It also creates `reports/tp03_summary.md`; add the three screenshot filenames
before submitting it.

`mlflow.db` holds metadata such as runs, metrics, tags, inputs, registered model
versions and aliases. `mlartifacts/` holds model files and logged artifacts. A
database without artifacts leaves model metadata but not a loadable model; model
files without the database lose the run and registry/alias relationships. Another
machine needs a compatible environment and project package plus access to shared
or exported metadata and artifacts; a local MLflow URI alone is insufficient.

## TP06 part 1: freeze the registered model for serving

The service serves one fixed numbered version, not an alias: `models:/telco-churn/1`
(source run `d8bc7abc5f6a49d7b8840d217f758963`, alias `candidate` at export time).
An alias can move; version 1 always means the same model.

Start the MLflow server (see TP03 part 5), then build the serving bundle:

```powershell
uv run python -m telco_churn.scripts.export_serving_model
```

The script:

1. checks that this environment matches the one MLflow recorded for version 1
   (Python 3.12.16, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4, scipy 1.18.1,
   cloudpickle 3.1.2, mlflow 3.18.0), and stops on any mismatch;
2. loads `models:/telco-churn/1` with `mlflow.sklearn.load_model` and saves it to
   `artifacts/serving/pipeline.joblib`;
3. scores `examples/customer.json` (one synthetic customer) with the TP02
   inference code and writes `artifacts/serving/model_info.json`. That file records
   the model name, version, source run ID, artifact SHA-256, input columns,
   `classes_`, the class-1 index, the threshold and the reference probability.

`artifacts/` is git-ignored: the model binary and generated metadata are rebuilt
with the command above, never committed. The folder stays on disk in the project
root, so a local Docker build can still copy it.

Checkpoint: score the same customer through the existing CLI and compare with
`reference_probability` in `model_info.json`:

```powershell
uv run python -c "import json, pandas as pd; pd.DataFrame([json.load(open('examples/customer.json'))]).to_csv('artifacts/customer.csv', index=False)"
uv run python -m telco_churn.scripts.predict_pipeline --artifact artifacts/serving/pipeline.joblib --input artifacts/customer.csv --output artifacts/customer_pred.csv
```

| Model version | Example | `classes_` | Class-1 index | Class-1 probability | Prediction |
| --- | --- | --- | --- | --- | --- |
| `telco-churn` 1 | `examples/customer.json` | `[0, 1]` | 1 | 0.5270874545122733 | 1 (churn) |

Loading `models:/telco-churn/1` from the registry with
`predict_registered_model --model-uri models:/telco-churn/1` gives the same
probability, so the frozen file matches the registered version.

## TP06 parts 2 and 3: serve the Pipeline and check the API contract

`telco_churn/api.py` loads `artifacts/serving/` once at startup. It checks the
artifact's SHA-256 against `model_info.json` before unpickling, and it never
contacts MLflow. Set `TELCO_SERVING_DIR` to serve a bundle from another folder.

```powershell
uv run --locked uvicorn telco_churn.api:app --host 127.0.0.1 --port 8000
```

- `GET /health` returns `{"status": "ok", "model_version": "1"}`.
- `POST /predict` takes one customer with the six TP02 input columns and returns
  `churn_probability` (class 1, located through `classes_`) and `model_version`.
- The request schema is strict: wrong types, extra fields or a missing field get a
  422. `TotalCharges` must be present but may be `null`. The interactive schema is at
  `http://127.0.0.1:8000/docs`.

Manual checks on the same `examples/customer.json` record (in PowerShell, call
`curl.exe`, not the `curl` alias):

```powershell
curl.exe -fsS http://127.0.0.1:8000/health
curl.exe -fsS -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@examples/customer.json"
uv run python -c "import json; d = json.load(open('examples/customer.json')); d.pop('Contract'); json.dump(d, open('artifacts/customer_no_contract.json', 'w'))"
curl.exe -sS -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@artifacts/customer_no_contract.json"
```

The same checks as one command. The reference probability is computed here, outside
the API: the script hashes `pipeline.joblib`, compares the hash with the manifest, and
scores the record with the TP02 `predict_batch`. Tolerance: absolute difference of at
most `1e-6`. The exit status is 0 when every check passes, 1 when a check fails, and 2
when the bundle or the API cannot be reached.

```powershell
uv run --locked python -m telco_churn.scripts.check_api_contract --url http://127.0.0.1:8000
```

| Check | Local API (port 8000) |
| --- | --- |
| `/health` | 200, `model_version` `"1"` (matches the manifest) |
| `/predict` | 200, `churn_probability` 0.5270874545122733, finite and in [0, 1], `model_version` `"1"` |
| API vs direct Pipeline | 0.5270874545122733 vs 0.5270874545122733, difference 0 (≤ 1e-6) |
| Missing `Contract` | `HTTP/1.1 422 Unprocessable Entity`, `{"type": "missing", "loc": ["body", "Contract"], "msg": "Field required"}` |

A healthy process or an HTTP 200 does not prove that the right model is packaged.
A stale bundle, a model retrained under the same version number, swapped class
columns or different preprocessing all still return a plausible probability in [0, 1].
Only the comparison with the reference ties the answer to version 1.
`tests/test_check_api_contract.py` shows this: it serves a wrongly trained Pipeline
under the right version, and health, predict and the 422 check all pass, but the
reference check fails.

## TP06 part 4: build and run a Docker image

The image contains the API, its locked dependencies and the serving bundle. It
needs no MLflow server and no host volume. Run `export_serving_model` (part 1)
first, because the build copies `artifacts/serving/`. Build from the repository
root, then run the container on host loopback port 8001:

```powershell
docker build -t telco-churn-api:v1 .
docker run --rm --name telco-tp06 -p 127.0.0.1:8001:8000 telco-churn-api:v1
```

Stop it with Ctrl+C or `docker stop telco-tp06`. `--rm` deletes the container
afterwards.

### Selected versions

Both images are pinned by tag, which is readable, and by digest, which cannot
change. A tag pushed again under the same name cannot silently change the build.

| Component | Image | Why this one |
| --- | --- | --- |
| Base | `python:3.12.16-slim-trixie` (Debian 13, slim), `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` | The same Python patch release as the model's `training_environment`, and it satisfies `requires-python ~=3.12.0`. |
| uv | `ghcr.io/astral-sh/uv:0.13.9`, `sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d` | The uv release that wrote `uv.lock`. |

`uv sync --locked --no-dev` installs exactly what `uv.lock` lists. It fails if
`pyproject.toml` and the lockfile disagree, and `UV_PYTHON_DOWNLOADS=never` stops
it from fetching a different Python. Inside the image the versions match
`model_info.json`: Python 3.12.16, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4,
scipy 1.18.1, cloudpickle 3.1.2 and mlflow 3.18.0.

The Dockerfile installs the third-party dependencies first, then the package
source, then the bundle. Editing the code or exporting the model again does not
reinstall the 130 packages.

### What goes into the image

`.dockerignore` works as an allowlist:

1. It ignores everything (`*`).
2. It adds back only `pyproject.toml`, `uv.lock`, `README.md` (flit needs it,
   because it is the declared project readme), `telco_churn/`,
   `artifacts/serving/pipeline.joblib` and `artifacts/serving/model_info.json`.
3. It excludes again any caches, `.env` files and MLflow tracking data inside
   those paths.

A new file in the project, such as a dataset, an `.env` file or `mlflow.db`,
stays out of the image unless it is added to the list. Both serving files are
named explicitly, so the ignore rules cannot drop them by accident.

Checked:

- The build context is 2.1 MB and holds only those files.
- In the running container, `ls -A /app` shows `.venv`, `README.md`, `artifacts`,
  `pyproject.toml`, `telco_churn` and `uv.lock`.
- A search for `.env*`, `.git`, `*.csv`, `mlflow.db*`, `mlruns` and `mlartifacts`
  outside the virtualenv finds nothing.

### Artifact path

The bundle is copied to the fixed path `/app/artifacts/serving/`, and
`TELCO_SERVING_DIR` points there. `model_info.json` names the model by file name
only (`"artifact": "pipeline.joblib"`). The API resolves that name relative to the
serving directory. No absolute path from the machine or folder where training or
export ran ends up in the image.

### Non-root user

The API runs as `app` (uid 10001). Everything under `/app` belongs to root. The
bundle files are read-only (`0444`), and the directories are `0755`. The process
can read the code, the virtualenv and the model but cannot change them: `touch` in
the serving directory gives `Permission denied`.

The first build failed this check:

- It used `COPY --chmod=0444` on its own. BuildKit also applied that mode to the
  directories COPY created, so `/app/artifacts/serving` became `dr--r--r--`.
- uid 10001 could not enter that directory. The API stopped at startup with
  `PermissionError: [Errno 13] Permission denied: '/app/artifacts/serving/model_info.json'`
  (exit code 3). It refused to start rather than serve without a model.
- The fix is `RUN mkdir -p /app/artifacts/serving` (mode `0755`) before the COPY.
- Running as root would have hidden the bug, because root ignores permission bits.

### Checks against the container

Run these from a second terminal while the container is running:

```powershell
curl.exe -fsS http://127.0.0.1:8001/health
curl.exe -fsS -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" --data-binary "@examples/customer.json"
curl.exe -sS -i -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" --data-binary "@artifacts/customer_no_contract.json"
uv run --locked python -m telco_churn.scripts.check_api_contract --url http://127.0.0.1:8001
```

| Check | Container (port 8001) |
| --- | --- |
| `/health` | 200, `{"status":"ok","model_version":"1"}` |
| `/predict` | 200, `churn_probability` 0.5270874545122733, `model_version` `"1"` |
| API vs direct Pipeline | 0.5270874545122733 vs 0.5270874545122733, difference 0 (≤ 1e-6) |
| Missing `Contract` | 422, `{"type": "missing", "loc": ["body", "Contract"], "msg": "Field required"}` |
| `check_api_contract` | 4/4 checks pass, exit status 0 |

The reference probability is computed on the host from the host copy of the
bundle. The copy in the image has the same SHA-256
(`5506a22ea36f71141ad02ec8c5c04168899719d2dc5c2b12cc4cc7df20d8cdce`, from
`sha256sum` in the container), and the API checks that hash again at startup.

### How the check rules out MLflow

No MLflow server was running during the check, because nothing was listening on
port 5000. The evidence that the container does not need one:

- `docker run` has no `-v`, so the model comes from the image, not from the host.
- The image contains no tracking data: no `mlflow.db`, `mlruns` or `mlartifacts`.
- In the container, after importing `telco_churn.api` and loading the bundle,
  `"mlflow" in sys.modules` is `False`.
- The container's only socket is the one listening on `0.0.0.0:8000`. It has no
  outbound connections (checked with `/proc/net/tcp`).

mlflow is still installed in the image, because `pyproject.toml` lists it as a
runtime dependency for the training and export scripts. That is most of the
1.41 GB image size. One possible improvement is to move mlflow into a separate
dependency group that the serving image does not install.

### Why Uvicorn binds to `0.0.0.0` while Docker publishes only on `127.0.0.1`

The container has its own network namespace, so the two addresses apply to
different machines.

- Inside the container, `127.0.0.1` is the container's own loopback, not the
  host's. Docker forwards published traffic to the container's bridge interface
  (`eth0`), not to its loopback. The Uvicorn log shows the health request
  arriving from `172.17.0.1`, the Docker bridge gateway.
- If Uvicorn listened only on `127.0.0.1`, it would never receive that traffic.
  Binding to `0.0.0.0` makes it listen on the container's interfaces. Those
  interfaces are reachable only through the Docker network and the port mapping.
- The `-p` mapping decides who can reach the API from outside. With
  `127.0.0.1:8001:8000`, Docker listens only on the host's loopback, so only
  programs on this machine can call the API.
- A plain `-p 8001:8000` would listen on every host interface. Other machines on
  the network could then reach an API that has no authentication.
