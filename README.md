# ML Specialization — Supervised Pipelines & Data Analysis

Technical reference and execution guide for the three supervised learning pipelines implemented in this repository: univariate linear regression (`SLR_Model.ipynb`), scaled multivariate linear regression (`Mf_SLR.ipynb`), and binary logistic classification (`LogR_model.ipynb`).

## Pipeline Architecture

Each track isolates preprocessing, parameter estimation, and downstream serialization or evaluation inside a self-contained Jupyter notebook:

```mermaid
%%{init: {
  "theme": "base",
  "flowchart": { "curve": "basis", "nodeSpacing": 50, "rankSpacing": 70, "padding": 24, "htmlLabels": true },
  "themeVariables": {
    "fontFamily": "Inter, Segoe UI, Helvetica, Arial, sans-serif",
    "fontSize": "15px",
    "lineColor": "#64748b",
    "edgeLabelBackground": "#ffffff"
  }
}}%%
flowchart TD

  subgraph slr_pipeline["<b>SLR</b> &nbsp;·&nbsp; Simple Linear Regression<br/><span style='font-size:12px;font-weight:400'>SLR_Model.ipynb</span>"]
    direction TB
    slr_prep(["<b>01 · Data Ingestion</b><br/><span style='font-size:12px'>Tensor formatting<br/><i>simple_data.csv</i></span>"])
    slr_train("<b>02 · Optimization</b><br/><span style='font-size:12px'>Iterative gradient descent<br/>Parameter convergence loop</span>")
    slr_eval[["<b>03 · Evaluation</b><br/><span style='font-size:12px'>Residuals, MSE &amp; cost diagnostics<br/>Loss &amp; fit evaluation</span>"]]
  end

  subgraph mlr_pipeline["<b>MLR</b> &nbsp;·&nbsp; Multiple Linear Regression<br/><span style='font-size:12px;font-weight:400'>Mf_SLR.ipynb</span>"]
    direction TB
    mlr_prep(["<b>01 · Feature Ingestion</b><br/><span style='font-size:12px'>Multivariate housing data<br/>Design matrix construction</span>"])
    mlr_train("<b>02 · Standardization &amp; Fit</b><br/><span style='font-size:12px'>Z-score feature scaling<br/>Conditioned gradient optimization</span>")
    mlr_eval[("<b>03 · Model Artifact</b><br/><span style='font-size:12px'>Serialized parameters &amp; scaler<br/>Persistent inference state</span>")]
  end

  subgraph log_pipeline["<b>LR</b> &nbsp;·&nbsp; Logistic Classification<br/><span style='font-size:12px;font-weight:400'>LogR_model.ipynb</span>"]
    direction TB
    log_prep(["<b>01 · Preprocessing</b><br/><span style='font-size:12px'>Tabular Titanic data<br/>Feature encoding &amp; target split</span>"])
    log_train("<b>02 · Optimization</b><br/><span style='font-size:12px'>Log-loss &amp; sigmoid<br/>Probabilistic decision boundary</span>")
    log_eval[["<b>03 · Calibration &amp; Audit</b><br/><span style='font-size:12px'>Threshold calibration<br/>Classification metric tuning</span>"]]
  end

  slr_prep -->|"feature & target vectors"| slr_train
  slr_train -->|"parameter estimates"| slr_eval
  slr_eval -.->|"hyperparameter & learning-rate feedback"| slr_train

  mlr_prep -->|"normalized feature matrix"| mlr_train
  mlr_train -->|"fitted weights & scaling stats"| mlr_eval

  log_prep -->|"design matrix & binary labels"| log_train
  log_train -->|"estimated class probabilities"| log_eval

  %% Lane containers
  classDef slrLane fill:#f5f9ff,stroke:#2563eb,stroke-width:2.5px,color:#0b1b3a,rx:14,ry:14
  classDef mlrLane fill:#fffaf0,stroke:#d97706,stroke-width:2.5px,color:#3b2406,rx:14,ry:14
  classDef logLane fill:#f4fcf6,stroke:#16a34a,stroke-width:2.5px,color:#06301a,rx:14,ry:14

  %% Nodes
  classDef slrNode fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#0b1b3a
  classDef mlrNode fill:#fde7b8,stroke:#d97706,stroke-width:1.5px,color:#3b2406
  classDef logNode fill:#c9f2d5,stroke:#16a34a,stroke-width:1.5px,color:#06301a

  %% Output / terminal nodes get a heavier border
  classDef slrOut fill:#bfdbfe,stroke:#1d4ed8,stroke-width:3px,color:#0b1b3a
  classDef mlrOut fill:#fcd68a,stroke:#b45309,stroke-width:3px,color:#3b2406
  classDef logOut fill:#a7ebbd,stroke:#15803d,stroke-width:3px,color:#06301a

  class slr_pipeline slrLane
  class mlr_pipeline mlrLane
  class log_pipeline logLane

  class slr_prep,slr_train slrNode
  class mlr_prep,mlr_train mlrNode
  class log_prep,log_train logNode
  class slr_eval slrOut
  class mlr_eval mlrOut
  class log_eval logOut

  %% Edge colors per lane (order = order of links above)
  linkStyle 0,1 stroke:#2563eb,stroke-width:2.5px
  linkStyle 2 stroke:#2563eb,stroke-width:2px,stroke-dasharray:6 5
  linkStyle 3,4 stroke:#d97706,stroke-width:2.5px
  linkStyle 5,6 stroke:#16a34a,stroke-width:2.5px
```

## Module Specifications

| Pipeline | Notebook Path | Stage DAG | Analytical & Modeling Scope |
| :--- | :--- | :--- | :--- |
| Simple Linear Regression | `Simple_Linear_Regression/SLR_Model.ipynb` | Sample data preparation -> Gradient descent training | Univariate feature-target mapping and iterative parameter updates via gradient descent |
| Multiple Linear Regression | `Multiple_Linear_Regression/Mf_SLR.ipynb` | House data preparation -> Feature scaling and regression -> Model artifact | Multi-feature housing dataset preprocessing, feature scaling for conditioning, regression fit, and artifact serialization |
| Logistic Classification | `Logistic_Regression/LogR_model.ipynb` | Titanic data preparation -> Classifier training -> Evaluation and tuning | Tabular Titanic feature engineering, probabilistic binary classifier training, prediction scoring, metric evaluation, and threshold/hyperparameter tuning |

## Environment Setup & Execution

1. Clone the repository and enter the workspace root:

   ```bash
   git clone [https://github.com/anshumanm-il/machine-learning-specialization-by-andrew-ng.git](https://github.com/anshumanm-il/machine-learning-specialization-by-andrew-ng.git)
   cd machine-learning-specialization-by-andrew-ng
   ```

2. Create and activate an isolated Python virtual environment (install required data-science and notebook packages such as `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `jupyterlab` as needed by each notebook):

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install jupyterlab numpy pandas matplotlib scikit-learn
   ```

3. Launch Jupyter Lab or run cells directly in your editor:

   ```bash
   jupyter lab
   ```

   Open `Simple_Linear_Regression/SLR_Model.ipynb`, `Multiple_Linear_Regression/Mf_SLR.ipynb`, or `Logistic_Regression/LogR_model.ipynb` and execute stages sequentially from top to bottom.
