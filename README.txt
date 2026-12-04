OPTIMAL TREE STRUCTURES IN DECISION TREES FOR LOAN APPROVAL PREDICTION

PROJECT OVERVIEW

This project implements a complete machine learning pipeline for predicting loan approval status using optimized Decision Tree Classifiers. The model addresses severe class imbalance (3.5:1 ratio) in the dataset consisting of 45,000 loan applications with suitable preprocessing, hyperparameter optimization, and comprehensive evaluation strategies.

DEPENDENCIES AND REQUIREMENTS

Python Version

Python 3.7 or higher

Core Libraries

pandas>=1.3.0
numpy>=1.20.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
seaborn>=0.11.0

INSTALLATION

Install all required dependencies using pip:

pip install pandas numpy scikit-learn matplotlib seaborn

Alternatively, create a virtual environment and install from requirements file:

python -m venv venv

On Windows:
venv\Scripts\activate

On Linux or macOS:
source venv/bin/activate

pip install pandas numpy scikit-learn matplotlib seaborn

Hardware Requirements

Minimum: 4GB RAM
Recommended: 8GB or higher RAM for GridSearchCV with multiple parameter combinations.

PROJECT STRUCTURE

ml_project_code.ipynb
Main project file (Jupyter Notebook that can be directly run on Google Colab).

loan_data.csv
Input dataset.

decision_tree_model.pkl
Trained model generated during training.

preprocessor.pkl
Fitted preprocessor generated during training.

feature_names.pkl
Feature names mapping generated during training.

categorical_cols.pkl
Categorical column list generated during training.

numerical_cols.pkl
Numerical column list generated during training.

decision_tree_simplified.png
Simplified tree visualization generated during training.

decision_tree_full.png
Full tree visualization generated during training.

README.md
Project documentation.

DATASET INFORMATION

Input Dataset: loan_data.csv

Dataset Source: Kaggle - Loan Approval Classification Data

Dataset Link:
https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data

The dataset contains 45,000 loan applications with the following features:

FEATURE DETAILS

person_age
Numerical feature representing the applicant's age.

person_income
Numerical feature representing annual income in USD.

person_emp_exp
Numerical feature representing employment experience in years.

person_gender
Categorical feature representing gender (M/F).

person_education
Categorical feature representing education level (High School, Bachelor, Master, Doctorate).

person_home_ownership
Categorical feature representing home ownership type (OWN, MORTGAGE, RENT).

loan_amnt
Numerical feature representing the requested loan amount in USD.

loan_intent
Categorical feature representing the purpose of the loan (DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT, PERSONAL, VENTURE).

loan_int_rate
Numerical feature representing the loan interest rate.

loan_percent_income
Numerical feature representing the loan amount as a percentage of income.

cb_person_cred_hist_length
Numerical feature representing credit history length in years.

credit_score
Numerical feature representing the applicant's credit score (0-850).

previous_loan_defaults_on_file
Categorical feature indicating whether the applicant has previous loan defaults (Yes/No).

loan_status
Target variable representing loan approval status.
0 = Not Approved
1 = Approved

TRAINING INSTRUCTIONS

STEP 1

Upload the ml_project_code.ipynb notebook to Google Colab.

STEP 2

Upload the loan_data.csv file to the same directory where the ml_project_code.ipynb file is present.

STEP 3

To begin training the model, run the ml_project_code.ipynb notebook on Google Colab. All required dependencies are already available in the default Google Colab environment. No special package installation is required.

TRAINING PROCESS OVERVIEW

1. DATA LOADING AND EXPLORATION (Section 2-3)

Loads loan_data.csv.

Analyzes class imbalance.

Generates class distribution visualizations.

2. DATA PREPROCESSING (Section 4-5)

Identifies categorical and numerical features.

Applies StandardScaler to numerical features.

Applies OneHotEncoder to categorical features with drop='first'.

Performs stratified train, validation, and test splitting (64%/16%/20%).

3. CLASS IMBALANCE HANDLING (Section 6)

Calculates balanced class weights.

Assigns higher weights to the minority class (approved loans).

Integrates class weights into model training.

4. HYPERPARAMETER OPTIMIZATION (Section 7)

Grid Search searches across 1,800 parameter combinations.

Cross-validation uses 3-fold stratified k-fold.

Scoring metric is F1-score, suitable for imbalanced data.

Parameters tuned:

criterion: ['gini', 'entropy']

max_depth: [None, 5, 7, 10, 15, 20]

min_samples_split: [2, 5, 10, 15, 20]

min_samples_leaf: [1, 2, 5, 7, 10]

class_weight: [balanced]

5. MODEL EVALUATION (Section 8-10)

Evaluates the model on training, validation, and test sets.

Computes Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

Generates confusion matrices and classification reports.

Checks for overfitting.

6. FEATURE IMPORTANCE ANALYSIS (Section 9)

Analyzes the importance of 23 features after encoding.

Generates bar charts and pie charts.

Identifies the top 10 most important features.

7. DECISION TREE VISUALIZATION (Section 11)

Generates a simplified decision tree with maximum depth 3 for readability.

Generates the complete decision tree visualization.

Saves visualizations as PNG files at 300 DPI.

8. MODEL ARTIFACT SAVING (Section 12)

Saves the trained model to decision_tree_model.pkl.

Saves the preprocessor to preprocessor.pkl.

Saves feature metadata to pickle files.

EXPECTED TRAINING TIME

Total runtime: 3-7 minutes, depending on system specifications.

GridSearchCV typically takes 80-90% of the total training time.

Progress is displayed in console output.

TRAINING OUTPUT

Upon successful completion, the training script generates the following console output:

Dataset statistics and class distribution.

Preprocessing information.

Best hyperparameters found.

Performance metrics including Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

Classification reports with confusion matrices.

Feature importance rankings.

Overfitting analysis.

Model summary and insights.

GENERATED FILES

decision_tree_model.pkl
Trained Decision Tree model.

preprocessor.pkl
Fitted preprocessing pipeline.

feature_names.pkl
Feature name mapping.

categorical_cols.pkl
Categorical feature list.

numerical_cols.pkl
Numerical feature list.

decision_tree_simplified.png
Simplified decision tree visualization.

decision_tree_full.png
Complete decision tree visualization.

INFERENCE INSTRUCTIONS

STEP 1

Upload the prediction_data.csv file to the same directory where the ml_project_code.ipynb notebook is present.

STEP 2

Run the cells in Section 14, which contain the inference function for new data in a separate CSV file.

The section defines the load_and_predict() function and calls it to obtain predictions for the new data.

LICENSE AND CREDITS

Project Author:

Pathlavath Vijay Bharth (M25CSA020)

Project Date: October 2025

Last Updated: November 1, 2025
