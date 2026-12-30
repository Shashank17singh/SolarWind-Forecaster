<div align="center">

# SolarWind Forecaster - 15-Minute Geomagnetic Storm ML

**A space weather pipeline and Scikit-learn Gradient Boosting model for 15-minute forecasting of geomagnetic storm risk from NASA/NOAA data**

![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Gradient%20Boosting-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NASA OMNI](https://img.shields.io/badge/NASA%20OMNI-Solar%20Wind-0B3D91?style=for-the-badge&logo=nasa&logoColor=white)
![Python](https://img.shields.io/badge/Python-Time%20Series-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</div>

---

![SolarWind Forecaster System Architecture](SolarWind-Forecaster.jpg)

> **Live Deployments:**
> * **Interactive Streamlit App:** [solarwind-forecaster.streamlit.app](https://solarwind-forecaster.streamlit.app/)

---

## Verified scope and validation

- **Functional / data scope:** The forecasting pipeline is designed for geomagnetic conditions, with a 15-minute short-term forecast target and NASA/NOAA ingestion; see [model training](src/model_training.py) and [ingestion](src/data_ingestion.py).
- **Automated validation:** 2 pytest tests passed ([GitHub Actions run, 2026-12-18](https://github.com/Shashank17singh/SolarWind-Forecaster/actions/runs/50378950793), commit `827bdfc`). No measured statement or branch coverage percentage was verified.
- **Measurement limits:** The [CME](models_deploy/cme_impact_model_meta.json), [satellite](models_deploy/sat_impact_model_meta.json) and [24-hour solar wind](models_deploy/solar_wind_lstm_24h_meta.json) metadata explicitly mark their metrics as stubs. They are not measured results. The raw training data are external; no audited row count or validated model performance is claimed.

## Overview

SolarWind Forecaster is a space weather analytics system designed to predict short-term geomagnetic storm disturbances ($Sym\text{-}H$ index) 15 minutes in advance. Ingesting solar wind magnetic field telemetry and plasma parameters from NASA OMNIWeb alongside solar flare observations from NOAA GOES XRS, the pipeline computes rolling statistical windows and temporal lag indicators to train an ensemble Gradient Boosting regressor. An interactive Streamlit dashboard enables researchers to visualize geomagnetic risks and analyze real-time storm probability curves.

---

## Architecture Overview

```mermaid
graph TD
    subgraph "Data Ingestion"
    A[NASA OMNIWeb 1-min Data] -->|Download & Clean| B(omni.csv)
    C[NOAA XRS Flare Data] -->|Parse Reports| D(flare_reports.csv)
    end

    subgraph "Feature Engineering"
    B --> E{Generate Rolling Windows}
    D --> E
    E --> F[dataset.csv]
    end

    subgraph "Model Training"
    F --> G(Train/Test Split)
    G --> H{Gradient Boosting Regressor}
    H -->|Hyperparameter Tuning| I[models/symh_model.joblib]
    end

    subgraph "Inference & UI"
    I --> J[Streamlit Dashboard]
    J -->|Real-Time Predictions| K[Geomagnetic Storm Risk %]
    end

    classDef io fill:#f9f0ff,stroke:#8a2be2,stroke-width:2px,color:#000;
    classDef core fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
    classDef logic fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000;

    class A,C,K io;
    class B,D,F,G,I core;
    class E,H,J logic;
```

---

## Features

| Feature | Description |
| ------- | ----------- |
| **Space Weather Ingestion** | Automated parsers for high-cadence 1-minute NASA OMNI interplanetary magnetic field (IMF) and plasma datasets |
| **Temporal Lag Engineering** | Generates 15-minute and 60-minute rolling window statistics (mean, variance, min/max) capturing solar shock wave transitions |
| **Gradient Boosting Core** | Scikit-learn ensemble regression tuned against multi-decade solar cycle historical records |
| **Exploratory Visualizations** | Interactive Streamlit interface displaying real-time predictions, historical storm distributions, and feature importance rankings |
| **Pipeline Automation** | Automated Makefile workflows and continuous integration suites via GitHub Actions |

---

## Technology Stack

| Component | Technologies |
| :-------- | :----------- |
| **Machine Learning** | `Scikit-learn` (GradientBoostingRegressor), `Joblib` |
| **Data Engineering** | `Pandas`, `NumPy`, `SciPy` |
| **Visualizations** | `Matplotlib`, `Seaborn`, `Streamlit` |
| **Automation & CI** | `Makefile`, `pytest`, `ruff`, GitHub Actions CI |

---

## Project Structure

```
SolarWind-Forecaster/
├── configs/                    # Pipeline configuration files
├── models_deploy/              # Serialized model weights and training metadata
├── notebooks/                  # Exploratory Data Analysis and evaluation notebooks
├── reports/                    # Model validation reports and plots
├── scripts/                    # Space weather data fetchers and mock generators
├── src/                        # Production pipeline modules
│   ├── data_ingestion.py       # NASA/NOAA dataset download and parsing
│   ├── feature_engineering.py  # Rolling windows and temporal lag computation
│   ├── data_sharding.py        # Time-series cross-validation sharding
│   ├── model_training.py       # Model training loop and hyperparameter optimization
│   ├── model_inference.py      # Real-time inference wrappers
│   └── experiments/            # Exploratory research experiments
├── tests/                      # Automated test suite
├── app.py                      # Streamlit interactive dashboard
├── Makefile                    # Automation targets (data, features, train, dashboard)
├── requirements.txt            # Python dependencies
├── ruff.toml                   # Code linting configuration
└── README.md
```

---

## Setup and Installation

### Prerequisites

- Python 3.11+
- `make` utility (optional, for automation shortcuts)

### 1. Clone the repository

```bash
git clone https://github.com/Shashank17singh/SolarWind-Forecaster.git
cd SolarWind-Forecaster
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run pipeline steps

Execute the end-to-end data pipeline using the Makefile:

```bash
# 1. Download and parse raw NASA/NOAA telemetry
make data

# 2. Extract rolling time-series features and lags
make features

# 3. Shard dataset and train Gradient Boosting model
make train
```

### 4. Launch the dashboard

Launch the Streamlit visualization interface:

```bash
make dashboard
# Or directly:
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Running the Tests

Execute automated unit tests with pytest:

```bash
pytest tests/
```

Run static code analysis and linting:

```bash
ruff check .
```

---

## Deployment

Live deployment is hosted on Streamlit Community Cloud at [solarwind-forecaster.streamlit.app](https://solarwind-forecaster.streamlit.app/).

Continuous Integration is enforced via `.github/workflows/ci.yml`, running automated unit tests and code validation on every push.

---

## Operational Considerations & Limitations

- **Satellite Telemetry Dependency**: Real-time geomagnetic predictions rely on continuous solar wind feeds from upstream satellites (ACE / DSCOVR); network dropouts trigger fallback forward-fill imputation.
- **Forecasting Horizons**: The 15-minute prediction horizon provides tactical operational warning for geomagnetically induced currents; extended multi-hour forecasting requires assimilating coronal mass ejection (CME) kinematic models.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
