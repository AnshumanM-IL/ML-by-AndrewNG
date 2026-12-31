# Machine Learning Specialization — Supervised Pipelines & Data Analysis

Technical reference and execution guide for the three supervised learning pipelines implemented in this repository: univariate linear regression (`SLR_Model.ipynb`), scaled multivariate linear regression (`Mf_SLR.ipynb`), and binary logistic classification (`LogR_model.ipynb`).

## Pipeline Architecture

Each track isolates preprocessing, parameter estimation, and downstream serialization or evaluation inside a self-contained Jupyter notebook:

```mermaid
flowchart TD
  subgraph group_logistic_classification["Logistic Classification"]
    node_titanic_data_preparation["Titanic data preparation<br/>[LogR_model.ipynb]"]
    node_classifier_training["Classifier training<br/>[LogR_model.ipynb]"]
    node_evaluation_and_tuning["Evaluation and tuning<br/>[LogR_model.ipynb]"]
  end

  subgraph group_multiple_linear_regression["Multiple Linear Regression"]
    node_house_data_preparation["House data preparation<br/>[Mf_SLR.ipynb]"]
    node_feature_scaling_and_regression["Feature scaling and regression<br/>[Mf_SLR.ipynb]"]
    node_model_artifact["Model artifact<br/>[Mf_SLR.ipynb]"]
  end

  subgraph group_simple_linear_regression["Simple Linear Regression"]
    node_sample_data_preparation["Sample data preparation<br/>[SLR_Model.ipynb]"]
    node_gradient_descent_training["Gradient descent training<br/>[SLR_Model.ipynb]"]
  end

  node_titanic_data_preparation -->|"prepares training data"| node_classifier_training
  node_classifier_training -->|"predicts and evaluates"| node_evaluation_and_tuning
  node_house_data_preparation -->|"prepares features"| node_feature_scaling_and_regression
  node_feature_scaling_and_regression -->|"saves model artifact"| node_model_artifact
  node_sample_data_preparation -->|"prepares training data"| node_gradient_descent_training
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
