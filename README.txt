OPTIMAL TREE STRUCTURES IN DECISION TREES FOR LOAN APPROVAL PREDICTION

PROJECT OVERVIEW

This project implements a complete machine learning pipeline for predicting loan approval status using optimized Decision Tree Classifiers. The model addresses severe class imbalance (3.5:1 ratio) in the dataset consisting of 45,000 loan applications with suitable preprocessing, hyperparameter optimization, and comprehensive evaluation strategies.

================================================================================

DEPENDENCIES & REQUIREMENTS

Python Version
- Python 3.7 or higher

Core Libraries

pandas>=1.3.0          # Data manipulation and analysis
numpy>=1.20.0          # Numerical computing
scikit-learn>=0.24.0   # Machine learning algorithms and preprocessing
matplotlib>=3.3.0      # Data visualization
seaborn>=0.11.0        # Statistical data visualization


INSTALLATION

Install all required dependencies using pip:

pip install pandas numpy scikit-learn matplotlib seaborn

Alternatively, create a virtual environment and install from requirements file:

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn

Hardware Requirements
- Minimum: 4GB RAM
- Recommended: 8GB+ RAM (for GridSearchCV with multiple parameter combinations)

================================================================================

PROJECT STRUCTURE

ml_project_code.ipynb              # Main project file (Jupyter Notebook that can be directly run on Google Colab)
loan_data.csv                      # Input dataset
decision_tree_model.pkl            # Trained model (generated during training)
preprocessor.pkl                   # Fitted preprocessor (generated during training)
feature_names.pkl                  # Feature names mapping (generated during training)
categorical_cols.pkl               # Categorical column list (generated during training)
numerical_cols.pkl                 # Numerical column list (generated during training)
decision_tree_simplified.png       # Simplified tree visualization (generated)
decision_tree_full.png             # Full tree visualization (generated)
README.txt                         # This file

================================================================================

DATASET INFORMATION

Input Dataset: loan_data.csv
Dataset Source: Kaggle - Loan Approval Classification Data
Go to the following link to download the dataset: https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data

The dataset contains 45,000 loan applications with the following features:

FEATURE DETAILS:

person_age                         | Numerical | Applicant's age
person_income                      | Numerical | Annual income in USD
person_emp_exp                     | Numerical | Employment experience in years
person_gender                      | Categorical | Gender (M/F)
person_education                   | Categorical | Education level (High School, Bachelor, Master, Doctorate)
person_home_ownership              | Categorical | Home ownership type (OWN, MORTGAGE, RENT)
loan_amnt                          | Numerical | Loan amount requested in USD
loan_intent                        | Categorical | Purpose of loan (DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT, PERSONAL, VENTURE)
loan_int_rate                      | Numerical | Loan interest rate (%)
loan_percent_income                | Numerical | Loan amount as % of income
cb_person_cred_hist_length         | Numerical | Credit history length in years
credit_score                       | Numerical | Credit score (0-850)
previous_loan_defaults_on_file     | Categorical | Has previous defaults (Yes/No)
loan_status                        | Categorical | TARGET: 0 = Not Approved, 1 = Approved

================================================================================

TRAINING INSTRUCTIONS

STEP 1: Upload the ml_project_code.ipynb notebook to Google Colab.

STEP 2: Upload the loan_data.csv file to the same directory where the ml_project_code.ipynb file is present. 

STEP 3: To begin Training the model run the ml_project_code.ipynb notebook on Google Colab. Note that all the dependencies are already
available on Google Colab default environment. No special package needs to be installed.

TRAINING PROCESS OVERVIEW

The training pipeline executes the following steps:

1. DATA LOADING & EXPLORATION (Section 2-3)
   - Loads loan_data.csv
   - Analyzes class imbalance
   - Generates class distribution visualizations

2. DATA PREPROCESSING (Section 4-5)
   - Identifies categorical and numerical features
   - Applies StandardScaler to numerical features
   - Applies OneHotEncoder to categorical features (drop='first')
   - Performs stratified train/validation/test split (64%/16%/20%)

3. CLASS IMBALANCE HANDLING (Section 6)
   - Calculates balanced class weights
   - Higher weights assigned to minority class (approved loans)
   - Weights integrated into model training

4. HYPERPARAMETER OPTIMIZATION (Section 7)
   - Grid Search: Searches across 1,800 parameter combinations
   - Cross-Validation: 3-fold stratified k-fold
   - Scoring Metric: F1-score (optimal for imbalanced data)
   - Parameters Tuned:
     * criterion: ['gini', 'entropy']
     * max_depth: [None, 5, 7, 10, 15, 20]
     * min_samples_split: [2, 5, 10, 15, 20]
     * min_samples_leaf: [1, 2, 5, 7, 10]
     * class_weight: [balanced]

5. MODEL EVALUATION (Section 8-10)
   - Evaluates on training, validation, and test sets
   - Computes: Accuracy, Precision, Recall, F1-Score, ROC-AUC
   - Generates confusion matrices and classification reports
   - Checks for overfitting

6. FEATURE IMPORTANCE ANALYSIS (Section 9)
   - Analyzes importance of 23 features (after one-hot encoding)
   - Generates bar charts and pie charts
   - Identifies top 10 most important features

7. DECISION TREE VISUALIZATION (Section 11)
   - Generates simplified tree (max depth 3) for readability
   - Generates complete tree visualization
   - Saves as PNG files (300 DPI)

8. MODEL ARTIFACT SAVING (Section 12)
   - Saves trained model to decision_tree_model.pkl
   - Saves preprocessor to preprocessor.pkl
   - Saves feature metadata to pickle files


EXPECTED TRAINING TIME

- Total Runtime: 3-7 minutes (depending on system specifications)
- GridSearchCV typically takes 80-90% of total time
- Progress is displayed in console output


TRAINING OUTPUT

Upon successful completion, the training script generates:

Console Output:
- Dataset statistics and class distribution
- Preprocessing information
- Best hyperparameters found
- Performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Classification reports with confusion matrices
- Feature importance rankings
- Overfitting analysis
- Model summary and insights

Generated Files:
- decision_tree_model.pkl - Trained model
- preprocessor.pkl - Preprocessing pipeline
- feature_names.pkl - Feature name mapping
- categorical_cols.pkl - Categorical feature list
- numerical_cols.pkl - Numerical feature list
- decision_tree_simplified.png - Simplified tree visualization
- decision_tree_full.png - Complete tree visualization

================================================================================

INFERENCE INSTRUCTIONS

STEP 1: Upload the prediction_data.csv file to the same directory where the ml_project_code.ipynb file is present.

STEP 2: Run the cells in Section 14: Inference function for new data in separate csv file which contains the function definition of the function load_and_predict()
and also calls the function for obtaining the predictions of the new data.


================================================================================


LICENSE & CREDITS

Project Authors: Akash Kashyap (M25CSE003), Arjun Baidya (M25CSA006), Pathlavath Vijay Bharth (M25CSA020)

Date: October 2025


================================================================================

Last Updated: November 1, 2025
