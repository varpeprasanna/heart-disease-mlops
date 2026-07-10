# Heart Disease Classification — End-to-End MLOps Pipeline

[![CI/CD](https://github.com/YOUR_USERNAME/heart-disease-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/heart-disease-mlops/actions)

An end-to-end, production-oriented MLOps system for predicting the presence of heart disease from patient clinical attributes.

The project covers the complete machine learning lifecycle:

- automated data acquisition and validation;
- exploratory data analysis;
- reusable preprocessing and feature engineering;
- baseline model training;
- hyperparameter tuning;
- cross-validation and model evaluation;
- MLflow experiment tracking and model registry;
- automated production model selection;
- FastAPI model serving;
- automated testing and code quality checks;
- Docker containerization;
- GitHub Actions CI/CD;
- Kubernetes deployment;
- Prometheus monitoring;
- Grafana visualization;
- structured application logging.

---

## 1. Problem Statement

The objective is to build a binary classification system that predicts whether a patient is likely to have heart disease based on clinical and demographic attributes.

The solution is designed as a reproducible and cloud-ready MLOps pipeline rather than only a machine learning notebook.

The final system supports:

1. reproducible dataset acquisition;
2. deterministic preprocessing;
3. multiple model experiments;
4. experiment and artifact tracking;
5. automated model selection;
6. reusable model packaging;
7. real-time REST inference;
8. automated testing and CI/CD;
9. containerized deployment;
10. Kubernetes orchestration;
11. production-style monitoring and logging.

---

## 2. Dataset

The project uses the **Heart Disease UCI Dataset** from the UCI Machine Learning Repository.

The implementation uses the processed Cleveland dataset.

### Dataset characteristics

- Rows: 303
- Input features: 13
- Target column: 1
- Total columns: 14
- Duplicate rows: 0
- Missing values: 6

Missing values are present in:

- `ca`: 4 values
- `thal`: 2 values

The original target contains values from `0` to `4`. For binary classification, it is transformed as:

- `0` → No Heart Disease
- `1, 2, 3, 4` → Heart Disease

Final class distribution:

- No Heart Disease: 164
- Heart Disease: 139

The raw dataset can be reproduced using the provided download script.

```bash
python -m scripts.download_data
```

The processed dataset can be generated using:

```bash
python -m scripts.prepare_data
```

---

## 3. Project Architecture

```text
                    ┌────────────────────────────┐
                    │ UCI Heart Disease Dataset  │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Download and Validation    │
                    │ Missing/Data Quality Checks│
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Exploratory Data Analysis  │
                    │ Jupyter + Visualizations   │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Reusable sklearn Pipeline  │
                    │ Impute / Encode / Scale    │
                    └─────────────┬──────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
          ┌───────────────────┐       ┌───────────────────┐
          │ Logistic          │       │ Random Forest     │
          │ Regression        │       │                   │
          └─────────┬─────────┘       └─────────┬─────────┘
                    │                           │
                    └─────────────┬─────────────┘
                                  ▼
                    ┌────────────────────────────┐
                    │ Hyperparameter Tuning      │
                    │ Cross-Validation           │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ MLflow Experiment Tracking │
                    │ Params / Metrics / Plots   │
                    │ Models / Artifacts         │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Automated Model Selection  │
                    │ Recall → ROC-AUC Tie-break │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Production sklearn Pipeline│
                    │ Preprocessing + Classifier │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ FastAPI Inference Service  │
                    │ /health /predict /metrics  │
                    │ /prometheus                │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Docker Container           │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Kubernetes Deployment      │
                    │ Two API Replicas           │
                    │ LoadBalancer Service       │
                    └─────────────┬──────────────┘
                                  │
                         ┌────────┴────────┐
                         ▼                 ▼
              ┌──────────────────┐  ┌──────────────────┐
              │ Prometheus       │  │ Structured Logs  │
              │ Metrics Scraping │  │ Prediction Events│
              └────────┬─────────┘  └──────────────────┘
                       │
                       ▼
              ┌──────────────────┐
              │ Grafana Dashboard│
              └──────────────────┘
```

---

## 4. Repository Structure

```text
heart-disease-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── architecture/
│   └── screenshots/
│
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── monitoring/
│
├── models/
│   └── production/
│
├── monitoring/
│   └── grafana/
│
├── notebooks/
│   └── EDA.ipynb
│
├── reports/
│   └── figures/
│
├── scripts/
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── verify_preprocessing.py
│   ├── train_baselines.py
│   ├── tune_models.py
│   ├── run_experiments.py
│   └── select_best_model.py
│
├── src/
│   ├── api/
│   ├── data/
│   ├── models/
│   ├── monitoring/
│   └── tracking/
│
├── tests/
│   ├── test_api.py
│   ├── test_model_selection.py
│   ├── test_models.py
│   ├── test_preprocessing.py
│   └── test_tuning.py
│
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── README.md
```

---

## 5. Exploratory Data Analysis

The EDA covers:

- dataset dimensions and schema;
- descriptive statistics;
- missing-value analysis;
- class distribution;
- numerical feature distributions;
- correlation analysis;
- chest-pain relationship with disease;
- age versus target;
- maximum heart rate versus target;
- categorical feature relationships.

Generated figures are stored under:

```text
reports/figures/
```

Important observations include:

- the final binary target is reasonably balanced;
- only `ca` and `thal` contain missing values;
- multiple clinical features show useful relationships with the target;
- preprocessing must handle both numerical and categorical variables.

The complete analysis is available in:

```text
notebooks/EDA.ipynb
```

---

## 6. Preprocessing and Feature Engineering

The project uses a reusable Scikit-learn preprocessing pipeline.

### Numerical features

- missing-value imputation;
- feature scaling.

### Categorical features

- missing-value imputation;
- one-hot encoding;
- unknown-category handling.

The train/test split is:

- Training rows: 242
- Test rows: 61

A stratified split preserves the target distribution.

After transformation:

- Training shape: `(242, 28)`
- Test shape: `(61, 28)`
- Final feature count: 28

The complete preprocessing logic is packaged with the classifier so training and inference use the same transformations.

This prevents training-serving skew.

Verify preprocessing with:

```bash
python -m scripts.verify_preprocessing
```

---

## 7. Model Development

Two classification algorithms are implemented:

1. Logistic Regression
2. Random Forest

Both models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- 5-fold cross-validation

### Baseline model results

| Model | Accuracy | Precision | Recall | F1 | Test ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9665 | 0.9025 |
| Random Forest | 0.8525 | 0.8065 | 0.8929 | 0.8475 | 0.9432 | 0.8927 |

Train baseline models:

```bash
python -m scripts.train_baselines
```

---

## 8. Hyperparameter Tuning

Hyperparameter tuning is applied to both classifiers.

The tuning process uses cross-validation with ROC-AUC as the optimization metric.

### Tuned results

| Model | Accuracy | Precision | Recall | F1 | Test ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Tuned Logistic Regression | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9654 | 0.9028 |
| Tuned Random Forest | 0.8525 | 0.8065 | 0.8929 | 0.8475 | 0.9491 | 0.9041 |

Run tuning:

```bash
python -m scripts.tune_models
```

---

## 9. Experiment Tracking with MLflow

MLflow tracks all experiments.

For each run, the project records:

- model parameters;
- held-out test metrics;
- cross-validation metrics;
- confusion matrix;
- ROC curve;
- classification report;
- serialized model.

Four principal experiment runs are compared:

- Logistic Regression
- Random Forest
- Tuned Logistic Regression
- Tuned Random Forest

Run all tracked experiments:

```bash
python -m scripts.run_experiments
```

Start the MLflow UI:

```bash
python -m mlflow ui --backend-store-uri "sqlite:///ABSOLUTE_PATH_TO_PROJECT/mlflow.db"
```

Open:

```text
http://127.0.0.1:5000
```

---

## 10. Production Model Selection

Model selection is automated and designed for the clinical classification objective.

The selection strategy prioritizes:

1. Recall
2. ROC-AUC as a tie-breaker
3. F1-score for additional comparison

Recall is prioritized because false negatives are particularly undesirable in heart-disease risk screening.

The selected production model is:

**Logistic Regression**

Production performance:

- Recall: 0.9286
- ROC-AUC: 0.9665
- F1-score: 0.8814
- CV ROC-AUC: 0.9025

Run model selection:

```bash
python -m scripts.select_best_model
```

The final reusable inference pipeline is stored under:

```text
models/production/
```

---

## 11. Automated Testing

The project uses Pytest for automated validation.

Tests cover:

- feature/target separation;
- stratified train/test splitting;
- row preservation;
- missing-value handling;
- train/test feature consistency;
- unknown categories;
- model training;
- probability validity;
- model availability;
- hyperparameter tuning;
- model-selection rules;
- missing metric validation;
- API health;
- API prediction;
- probability consistency;
- missing input rejection;
- invalid category rejection;
- invalid age rejection.

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

The CI pipeline is configured to stop when tests or code-quality checks fail.

---

## 12. FastAPI Inference Service

The trained model is served using FastAPI.

### Available endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | API and model health |
| `/predict` | POST | Generate prediction |
| `/metrics` | GET | Human-readable application metrics |
| `/prometheus` | GET | Prometheus-compatible metrics |
| `/docs` | GET | Swagger API documentation |

Start locally:

```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Open Swagger UI:

```text
http://localhost:8000/docs
```

### Sample request

```json
{
  "age": 63,
  "sex": 1,
  "cp": 1,
  "trestbps": 145,
  "chol": 233,
  "fbs": 1,
  "restecg": 2,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 2.3,
  "slope": 3,
  "ca": 0,
  "thal": 6
}
```

### Sample response

```json
{
  "prediction": 0,
  "prediction_label": "No Heart Disease",
  "probability_no_heart_disease": 0.834465,
  "probability_heart_disease": 0.165535,
  "model_name": "heart-disease-classifier"
}
```

---

## 13. Docker Containerization

The API is packaged as a Docker image containing:

- API code;
- production model;
- preprocessing pipeline;
- Python dependencies;
- runtime configuration.

Build:

```bash
docker build -t heart-disease-api:1.2 .
```

Run:

```bash
docker run -d \
  --name heart-disease-api \
  -p 8000:8000 \
  heart-disease-api:1.2
```

Verify:

```bash
curl http://localhost:8000/health
```

The container includes a health check and can be tested independently of the host Python environment.

---

## 14. CI/CD with GitHub Actions

GitHub Actions automates project validation.

The pipeline includes:

1. code quality and linting;
2. complete automated test suite;
3. model/training validation;
4. Docker image build and verification.

The workflow fails automatically when:

- linting fails;
- tests fail;
- build validation fails.

Workflow definition:

```text
.github/workflows/ci.yml
```

Every push and pull request can be validated before deployment.

---

## 15. Kubernetes Deployment

The Dockerized API is deployed to local Kubernetes using Docker Desktop Kubernetes.

The deployment uses:

- 2 API replicas;
- rolling updates;
- resource requests and limits;
- liveness probes;
- readiness probes;
- LoadBalancer service.

Deploy:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Verify:

```bash
kubectl get deployments
kubectl get pods
kubectl get services
kubectl rollout status deployment/heart-disease-api
```

Test:

```bash
curl http://localhost/health
```

The local Kubernetes deployment is accessed through:

```text
http://localhost
```

---

## 16. Monitoring and Logging

The production-style monitoring stack uses:

- structured application logging;
- application metrics;
- Prometheus;
- Grafana.

### Prometheus metrics

The API exposes:

```text
heart_disease_predictions_total
heart_disease_predictions_by_class_total
heart_disease_prediction_errors_total
heart_disease_prediction_latency_seconds
```

Prometheus uses Kubernetes service discovery to scrape both API replicas independently.

Monitoring verifies:

- API replica availability;
- total predictions;
- predictions by class;
- prediction errors;
- prediction latency.

### Grafana dashboard

The provisioned Grafana dashboard displays:

- Healthy API Replicas
- Total Predictions
- Prediction Errors
- P95 Prediction Latency
- Prediction Rate
- Predictions by Class
- Prediction Latency Trends

The verified monitoring state demonstrated:

- 2 healthy API replicas;
- 20 successful predictions;
- 0 prediction errors;
- P95 latency monitoring.

---

## 17. Clean Setup Instructions

### Prerequisites

Install:

- Python 3.12
- Git
- Docker Desktop
- Kubernetes enabled in Docker Desktop
- kubectl

### Clone

```bash
git clone https://github.com/YOUR_USERNAME/heart-disease-mlops.git
cd heart-disease-mlops
```

### Create environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### Reproduce the ML workflow

```bash
python -m scripts.download_data
python -m scripts.prepare_data
python -m scripts.verify_preprocessing
python -m scripts.train_baselines
python -m scripts.tune_models
python -m scripts.run_experiments
python -m scripts.select_best_model
```

### Run tests

```bash
python -m pytest tests/ -v
```

### Run API

```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### Run with Docker

```bash
docker build -t heart-disease-api:1.2 .
docker run -d --name heart-disease-api -p 8000:8000 heart-disease-api:1.2
```

### Deploy to Kubernetes

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Monitoring manifests can then be applied from the repository monitoring directories.

---

## 18. Reproducibility

The project is designed so that a clean environment can reproduce the complete workflow.

Reproducibility is supported by:

- automated dataset download;
- deterministic preprocessing;
- fixed train/test random state;
- reusable Scikit-learn pipeline;
- requirements files;
- automated tests;
- MLflow experiment tracking;
- production model selection report;
- Docker packaging;
- Kubernetes manifests;
- provisioned monitoring configuration.

---

## 19. Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Model Serving | FastAPI |
| Testing | Pytest |
| Code Quality | Ruff |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Orchestration | Kubernetes |
| Monitoring | Prometheus |
| Dashboards | Grafana |
| Version Control | Git and GitHub |

---

## 20. Key Results

The project successfully demonstrates an end-to-end MLOps lifecycle.

Final selected model:

**Logistic Regression**

Performance:

- Accuracy: 0.8852
- Precision: 0.8387
- Recall: 0.9286
- F1-score: 0.8814
- ROC-AUC: 0.9665
- CV ROC-AUC: 0.9025

Deployment:

- 2 Kubernetes API replicas
- Health and readiness monitoring
- Load-balanced inference
- Prometheus metrics
- Grafana dashboard
- Structured prediction logging

---

## 21. Disclaimer

This project is developed for academic and educational purposes.

The model is not intended for real-world medical diagnosis or clinical decision-making.

---

## Author

**Prasanna Varpe**

M.Tech Artificial Intelligence and Machine Learning  
BITS Pilani WILP

---

## Repository

Replace this section with the final repository URL:

```text
https://github.com/YOUR_USERNAME/heart-disease-mlops
```