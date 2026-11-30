# Data Analytics Automation

An interactive Python application for profiling and preprocessing tabular CSV
data, recommending a model workflow through a language-model API, and evaluating
classification or regression models.

## What the project does

1. Loads a CSV and asks for its target column.
2. Profiles the data and requests preprocessing recommendations from the
   configured Qwen API.
3. Validates recommendations against supported operations and applies them.
   Categorical encoding is deferred until the selected model workflow needs it.
4. Collects dataset and model statistics, then asks the API to recommend a
   model family.
5. Runs the applicable optimization and evaluation workflow and prints results.

The app currently accepts one CSV file per run. It prints processed data and
workflow results to the console; it does not save a processed CSV automatically.

## Models and workflows

### Regression

`main.py` supports these recommended workflows:

- **K-Nearest Neighbors Regressor** (`knn_regression/`): feature selection,
  cross-validation, tuning, and holdout evaluation. Scaling is fitted within
  the training data in each fold to avoid leakage.
- **Random Forest Regressor** (`random_forest_regression/`): feature selection,
  bounded hyperparameter search, cross-validation, and holdout evaluation.
- **Regularized linear regression** (`linear_regression/`): Lasso, Ridge, and
  Elastic Net model configurations, cross-validation, feature selection, and
  holdout evaluation. Scaling is fitted on training data only.

Model recommendation is not model training: the API returns a candidate
ranking, and the local Python workflows perform evaluation. See each model
package's README for its detailed options and limitations.

### Classification

- **Logistic Regression** is the classification workflow currently connected
  to `main.py`. Its optimization can evaluate regularized **Lasso**,
  **Ridge**, and **Elastic Net** configurations, including probability
  thresholds.
- A separate **Random Forest Classifier** workflow is implemented in
  `random_forest_classifier/` and can be called programmatically. It is not
  currently dispatched by `main.py`.
- The recommendation prompt also lists `KNeighborsClassifier`, but this
  repository does not currently contain a corresponding classification
  workflow. `main.py` does not train it.
  
## Start the Kaggle Qwen API

The Kaggle startup script is [`kaggle_qwen_api.py`](kaggle_qwen_api.py). To run
it in Kaggle:

1. Open or create a Kaggle notebook and enable Internet access in the notebook
   settings so the cell can install Ollama, download `qwen3:8b`, and fetch
   Cloudflare Tunnel.
2. In the notebook, add one code cell. Open `kaggle_qwen_api.py` from the
   repository, copy its entire contents, and paste them into that cell.
3. Run the cell and wait for **Qwen API is ready!**. The final output prints
   **API URL** and **API TOKEN**.
4. Keep that Kaggle session and cell running while using this application.

The tunnel URL and randomly generated API token are temporary. If the Kaggle
session or startup cell is restarted, run the cell again and replace both
values in your local `.env`. Do not share the notebook output or token: anyone
with the URL and token can call the generation endpoint.

The cell starts Ollama, downloads `qwen3:8b` if needed, starts an authenticated
FastAPI service, exposes it through a temporary Cloudflare Tunnel, and checks
the tunnel health endpoint. The health endpoint is public; `/generate`
requires the bearer token.

## Local setup

Run these commands in PowerShell from the repository directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env_demo .env
```

Once the Kaggle cell has printed its connection details, edit `.env` and use
those values:

```dotenv
API_URL=https://<your-temporary-tunnel>.trycloudflare.com
API_TOKEN=<token-printed-by-the-kaggle-cell>
```

Use the base URL exactly as printed; do **not** append `/generate`. The local
agents append that path and send the token in the `Authorization: Bearer ...`
header. `.env` is ignored by Git; keep it private and never commit the token.

## Run the application

With the virtual environment active and the Kaggle API still running:

```powershell
python main.py
```

Enter the path to one CSV file and the target column when prompted. The target
type determines whether classification or regression is recommended.
Regression recommendations dispatch to the implemented KNN, Random Forest, or
regularized linear workflow. Classification currently trains only when
Logistic Regression is the top recommendation; other classification
recommendations are returned without training. Numerical model metrics and
final selections are printed to the console.

## API contract

The agents send a `POST` request to `<API_URL>/generate`, with a bearer token
and a JSON body shaped like:

```json
{
  "prompt": "Dataset description and instructions for the agent",
  "think": false
}
```

The service responds with JSON containing a string-valued `response` field.
The Kaggle cell in `kaggle_qwen_api.py` implements this contract. A different
provider can be used if it supports the same URL path, authentication, request,
and response format.

## Preprocessing

The preprocessing agent can recommend the operations supported by the
validator:

- **Missing values:** `fill_missing_values`,
  `fill_missing_values_by_group`, `remove_missing_values`
- **Categorical encoding:** `one_hot_encode`, `label_encode`, `ordinal_encode`
- **Numeric scaling:** `standard_scale`, `min_max_scale`
- **Outliers:** `detect_outliers` (removes detected rows)

The validator checks proposed operations against the dataset report, supported
parameters, column types, and target-column restrictions. Details are in
[`preproccessing/preproccesing_README.md`](preproccessing/preproccesing_README.md).

## Project layout

```text
.
├── main.py
├── kaggle_qwen_api.py
├── requirements.txt
├── .env_demo
├── agents_code/
│   ├── classification_agent.py
│   ├── feature_optimization_linear_model.py
│   ├── linear_regression_agent.py
│   ├── logistic_regression_agent.py
│   ├── preprocessing_agent.py
│   ├── rfr_agent.py
│   ├── build_knowledge_index.py
│   ├── retrieve_knowledge.py
│   ├── store_knowledge.py
│   ├── knowledge.index
│   ├── knowledge_base.json
│   └── knowledge_metadata.json
├── dataset_stats/
│   ├── column_analysis.py
│   ├── description.py
│   ├── model_statistics.py
│   ├── model_statistics_classification.py
│   ├── open_file.py
│   ├── dataset_stats_readme.md
│   └── test_*.py
├── preproccessing/
│   ├── deferred_encoding.py
│   ├── drop_rows_with_missing_values.py
│   ├── impute_missing_values.py
│   ├── label_encoding.py
│   ├── min_max_scaler.py
│   ├── one_hot_encoding.py
│   ├── ordinal_encoding.py
│   ├── outlier_detection.py
│   ├── standard_scaler.py
│   ├── validation.py
│   ├── preproccesing_README.md
│   └── test_deferred_encoding.py
├── linear_regression/
│   ├── feature_selection.py
│   ├── fold_manager.py
│   ├── linear_model.py
│   ├── model_selection.py
│   ├── optimization_loop.py
│   ├── optimization_workflow.py
│   ├── results_json.py
│   ├── split_data.py
│   ├── folds*.json
│   └── test_*.py
├── logistic_regression/
│   ├── data_split.py
│   ├── feature_selection.py
│   ├── folds.py
│   ├── logistic_model.py
│   ├── main_logistic_workflow.py
│   ├── optimization.py
│   ├── optimization_loop.py
│   ├── README.md
│   └── tests/
├── knn_regression/
│   ├── data_split.py
│   ├── feature_selection.py
│   ├── folds.py
│   ├── knn_model.py
│   ├── main_knn_workflow.py
│   ├── optimization.py
│   ├── README.md
│   └── tests/
├── random_forest_classifier/
│   ├── data_split.py
│   ├── feature_selection.py
│   ├── folds.py
│   ├── optimization.py
│   ├── random_forest_model.py
│   ├── README.md
│   ├── tuning_report.py
│   ├── workflow.py
│   └── tests/
├── random_forest_regression/
│   ├── data_split.py
│   ├── feature_selection.py
│   ├── folds.py
│   ├── main_rf_workflow.py
│   ├── optimization.py
│   ├── random_forest_model.py
│   ├── README.md
│   ├── tuning_report.py
│   └── tests/
├── test_main_classification.py
├── test_main_optimization.py
├── test_main_random_forest.py
└── example CSV datasets
```

Additional package documentation:

- [Dataset statistics](dataset_stats/dataset_stats_readme.md)
- [KNN regression](knn_regression/README.md)
- [Logistic regression](logistic_regression/README.md)
- [Random Forest classification](random_forest_classifier/README.md)
- [Random Forest regression](random_forest_regression/README.md)
- [Linear regression](linear_regression/linear_regression_readme.md)

## Tests

Install the runtime dependencies, then run all tests from the repository root:

```powershell
python -m pip install pytest
python -m pytest
```

To run a focused package test suite, for example:

```powershell
python -m pytest knn_regression/tests -q
python -m pytest random_forest_classifier/tests -q
python -m pytest random_forest_regression/tests -q
```
