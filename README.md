# ML Specialization — Supervised Pipelines & Data Analysis

Technical reference and execution guide for the three supervised learning pipelines implemented in this repository: univariate linear regression (`SLR_Model.ipynb`), scaled multivariate linear regression (`Mf_SLR.ipynb`), and binary logistic classification (`LogR_model.ipynb`).

## Pipeline Architecture

Each track isolates preprocessing, parameter estimation, and downstream serialization or evaluation inside a self-contained Jupyter notebook:

[![Architecture diagram of anshumanm-il/ml-by-andrewng](https://gitdiagram.com/anshumanm-il/ml-by-andrewng/diagram.png)](https://gitdiagram.com/anshumanm-il/ml-by-andrewng?utm_source=readme&utm_medium=picture)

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
