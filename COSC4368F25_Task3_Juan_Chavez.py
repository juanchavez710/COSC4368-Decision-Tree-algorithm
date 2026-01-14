
# Heart Disease Prediction - Decision Tree Code

## Python Code for Task 3
"""
COSC4368F25_Task3_Heart_Disease_Prediction
Decision Tree Classification for Heart Disease Prediction
Author: Juan Chavez
Date: October 2025

Requirements:
- pandas
- numpy
- scikit-learn

Install with: pip install pandas numpy scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*70)
print("HEART DISEASE PREDICTION USING DECISION TREES")
print("="*70)

# Load the dataset
try:
    df = pd.read_csv('heart-disease2.csv')
    print("\nDataset loaded successfully")
    print(f"Dataset shape: {df.shape}")
except FileNotFoundError:
    print("\nError: 'heart-disease2.csv' not found!")
    print("Please download the dataset and place it in the same directory.")
    exit()

# Display basic information
print("\n" + "="*70)
print("DATASET OVERVIEW")
print("="*70)
print(f"\nNumber of samples: {len(df)}")
print(f"Number of features: {df.shape[1] - 1}")
print(f"Target variable: 'target' (0=No Disease, 1=Disease)")

# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# Display class distribution
print("\nClass Distribution:")
print(df['target'].value_counts())
no_disease_count = (df['target']==0).sum()
disease_count = (df['target']==1).sum()
print(f"  No Disease (0): {no_disease_count} ({no_disease_count/len(df)*100:.1f}%)")
print(f"  Disease (1): {disease_count} ({disease_count/len(df)*100:.1f}%)")

# Separate features and target
x = df.drop('target', axis=1)
y = df['target']

print(f"\nFeatures used: {list(x.columns)}")

# ============================================================================
# TASK 1A: Build Decision Tree Models (Train without cross-validation)
# ============================================================================

print("\n" + "="*70)
print("TASK 1A: TRAINING DECISION TREE MODELS")
print("="*70)

# Define max depths as specified in Task 1A
max_depths_task_a = [3, 7, 11, 15]

# Split data for initial training
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Store trained models
trained_models = {}

print("\nTraining Decision Trees with specified max_depths...")
print("-"*70)

for depth in max_depths_task_a:
    print(f"\nTraining Decision Tree with max_depth={depth}...")
    
    # Create and train Decision Tree classifier
    dt_model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42,
        criterion='gini'
    )
    
    # Train the model
    dt_model.fit(X_train, y_train)
    
    # Make predictions on test set
    y_pred = dt_model.predict(X_test)
    
    # Calculate metrics on test set
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    
    # Store the trained model
    trained_models[depth] = dt_model
    
    print(f"  Test Set Performance:")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"  Model saved for comparison")

# ============================================================================
# TASK 1B: Perform 5-Fold Cross-Validation
# ============================================================================

print("\n" + "="*70)
print("TASK 1B: 5-FOLD CROSS-VALIDATION")
print("="*70)

# Define max depths for cross-validation (as per table in Task 1B)
max_depths_task_b = [2, 3, 5, 8, 12]

# Store results
results = {
    'Max Depth': [],
    'Accuracy': [],
    'Precision': [],
    'Recall': []
}

print("\nPerforming 5-fold cross-validation for each max_depth...")
print("-"*70)

for depth in max_depths_task_b:
    print(f"\nCross-validating Decision Tree with max_depth={depth}...")
    
    # Create Decision Tree classifier
    dt_model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42,
        criterion='gini'
    )
    
    # Perform 5-fold cross-validation with multiple metrics
    cv_results = cross_validate(
        dt_model, 
        x, 
        y, 
        cv=5,
        scoring=['accuracy', 'precision', 'recall'],
        return_train_score=False
    )
    
    # Calculate mean scores
    accuracy = cv_results['test_accuracy'].mean()
    precision = cv_results['test_precision'].mean()
    recall = cv_results['test_recall'].mean()
    
    # Store results
    results['Max Depth'].append(depth)
    results['Accuracy'].append(accuracy)
    results['Precision'].append(precision)
    results['Recall'].append(recall)
    
    acc_std = cv_results['test_accuracy'].std()
    prec_std = cv_results['test_precision'].std()
    rec_std = cv_results['test_recall'].std()
    
    print(f"  Mean Accuracy:  {accuracy:.4f} (std: {acc_std:.4f})")
    print(f"  Mean Precision: {precision:.4f} (std: {prec_std:.4f})")
    print(f"  Mean Recall:    {recall:.4f} (std: {rec_std:.4f})")

# Display Results Table
print("\n" + "="*70)
print("RESULTS SUMMARY TABLE (TASK 1B)")
print("="*70)

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

# ============================================================================
# Comparison Between Task 1A and Task 1B Models
# ============================================================================

print("\n" + "="*70)
print("COMPARISON: TASK 1A vs TASK 1B MODELS")
print("="*70)

print("\nComparing overlapping max_depth values (3):")
print("-"*70)

# Find common depth
common_depth = 3
if common_depth in max_depths_task_a:
    task_a_model = trained_models[common_depth]
    task_a_pred = task_a_model.predict(X_test)
    task_a_acc = accuracy_score(y_test, task_a_pred)
    task_a_prec = precision_score(y_test, task_a_pred)
    task_a_rec = recall_score(y_test, task_a_pred)
    
    print(f"\nTask 1A (max_depth={common_depth}, Single Train-Test Split):")
    print(f"  Accuracy:  {task_a_acc:.4f}")
    print(f"  Precision: {task_a_prec:.4f}")
    print(f"  Recall:    {task_a_rec:.4f}")

if common_depth in results['Max Depth']:
    idx = results['Max Depth'].index(common_depth)
    print(f"\nTask 1B (max_depth={common_depth}, 5-Fold Cross-Validation):")
    print(f"  Accuracy:  {results['Accuracy'][idx]:.4f}")
    print(f"  Precision: {results['Precision'][idx]:.4f}")
    print(f"  Recall:    {results['Recall'][idx]:.4f}")