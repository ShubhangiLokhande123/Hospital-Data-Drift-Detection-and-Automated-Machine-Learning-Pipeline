# Hospital Data Drift Detection and Automated Machine Learning Pipeline

## Project Objective

Healthcare machine learning systems operate in highly dynamic environments. Patient demographics, disease prevalence, clinical protocols, and data collection systems evolve continuously. These changes can silently degrade model performance over time, a phenomenon known as **data drift** and **concept drift**.

The primary objectives of this project are:

* Build an **end-to-end automated ML pipeline** for hospital data
* Train and evaluate predictive models on historical clinical data
* **Detect data drift and performance degradation** over time
* Provide a structured framework for alerts and retraining

This project demonstrates how machine learning models can be **monitored in production**, not just trained once and forgotten.

---

## About the Dataset

The dataset represents **hospital or clinical records**, where each row corresponds to a patient encounter. Columns include:

* Patient demographics (age, gender, vitals)
* Clinical indicators and laboratory results
* Administrative or treatment-related attributes
* A **target variable** representing a clinical outcome

### Key Characteristics

* Mixed numerical and categorical features
* Missing values due to real-world collection
* Class imbalance
* Sensitivity to distribution shifts

---

## System Architecture

The project follows a **modular ML pipeline** architecture:

1. Data loading and validation
2. Data preprocessing
3. Train–test split
4. Model training
5. Model evaluation
6. Data drift detection
7. Performance monitoring
8. Automated alerts

This structure aligns with modern **MLOps best practices**.

---

## End-to-End Pipeline (Pseudocode)

```text
Algorithm: Hospital ML Pipeline with Drift Detection
Input: Historical dataset D, target column y
Output: Trained model M, drift and performance alerts

1. Load dataset D
2. Validate schema and target column
3. Preprocess data:
   a. Handle missing values
   b. Encode categorical features
   c. Scale numerical features
4. Split D into train and test sets
5. Train baseline model M1
6. Train advanced model(s) M2
7. Evaluate models using accuracy and ROC-AUC
8. Store reference performance metrics
9. For each new batch of data D_new:
   a. Compare feature distributions with reference data
   b. Detect data drift
   c. Evaluate model performance on D_new
   d. Detect performance degradation
   e. Trigger alerts if thresholds are exceeded
```

---

## Data Preprocessing

### Data Validation

* Target column existence checks
* Empty dataset validation
* Feature–label compatibility verification

### Missing Value Handling

* Mean or median imputation for numerical features
* Most-frequent imputation for categorical features

### Feature Encoding and Scaling

Categorical variables are encoded numerically, and numerical features are scaled when required to support model convergence.

---

## Train–Test Split Strategy

The dataset is split into training and testing subsets to prevent data leakage and ensure unbiased evaluation.

```text
Algorithm: Train–Test Split
Input: Feature matrix X, target y
Output: X_train, X_test, y_train, y_test

1. Shuffle dataset
2. Split data using predefined ratio (e.g., 70/30)
3. Return training and testing subsets
```

---

## Machine Learning Models

### Baseline Model

A simple interpretable model such as **Logistic Regression** is used to establish a performance baseline.

**Importance:**

* High interpretability for clinicians
* Regulatory compatibility
* Benchmark for advanced models

```text
Algorithm: Baseline Model Training
1. Initialize Logistic Regression model
2. Fit model on training data
3. Generate predictions on test data
4. Compute evaluation metrics
```

---

### Tree-Based Models

Decision Trees and Random Forests capture non-linear relationships and feature interactions common in hospital data.

**Importance:**

* Models complex clinical interactions
* Handles mixed feature types
* Robust to outliers

```text
Algorithm: Tree-Based Model Training
1. Initialize tree-based classifier
2. Train model on training data
3. Predict outcomes on test data
4. Evaluate performance metrics
```

---

### Ensemble Models

Multiple learners are combined to improve robustness and reduce variance.

**Importance:**

* Improved generalization
* Strong performance on noisy medical datasets

```text
Algorithm: Ensemble Model Training
1. Initialize ensemble classifier
2. Combine multiple weak learners
3. Train on training dataset
4. Evaluate ensemble performance
```

---

## Model Evaluation

Evaluation metrics include:

* Accuracy
* ROC-AUC for class separability

Using multiple metrics is critical in healthcare due to class imbalance and asymmetric error costs.

---

## Data Drift Detection

### Definition

Data drift occurs when incoming data distributions differ from training data.

### Detection Techniques

* Feature-wise statistical comparisons
* Reference vs current distribution analysis
* Threshold-based drift alerts

```text
Algorithm: Data Drift Detection
Input: Reference data D_ref, new data D_new
Output: Drift flag

1. For each feature f:
   a. Compute distribution statistics for D_ref and D_new
   b. Measure distribution difference
2. If difference > threshold for any feature:
   a. Flag data drift
```

---

## Performance Degradation Monitoring

Model performance is continuously compared against reference metrics.

```text
Algorithm: Performance Drift Detection
Input: Reference metric R, current metric C
Output: Performance alert

1. Compute degradation = R - C
2. If degradation > allowed threshold:
   a. Trigger performance alert
```

---

## Automation and Pipeline Execution

All stages are executed through an automated pipeline function enabling reproducibility, scalability, and production readiness.

```text
Algorithm: Automated Pipeline Execution
1. Execute preprocessing module
2. Train and evaluate models
3. Run drift detection
4. Generate alerts and reports
```

---

## Why This Project Matters

In healthcare, model failure is a **patient safety risk**. This project demonstrates responsible AI deployment through continuous monitoring.

---

## Conclusion

This project addresses the full ML lifecycle including preprocessing, training, evaluation, drift detection, and automation, providing a scalable foundation for healthcare MLOps.

---

## Appendix: Mapping Sections to Notebook Code

### Data Loading

* `pandas.read_csv()`
* `df.head()`, `df.info()`

### Preprocessing

* `SimpleImputer` for missing values
* Encoding categorical variables

### Model Training

* Baseline classifier training
* Tree-based and ensemble models

### Evaluation and Drift Detection

* `accuracy_score`, `roc_auc_score`
* Statistical drift comparison logic

This GitHub Markdown README ensures every conceptual section is directly traceable to the implementation in `hospital-data-drift-detection-autom.ipynb`.
