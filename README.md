# Wine Quality Prediction - CS-471 Final Project

This project implements a comprehensive machine learning analysis to predict wine quality based on chemical properties using regression and decision tree algorithms.

**Author**: Jeffrey Hansen

## Project Overview

The analysis addresses all required components:

### 1. Exploratory Data Analysis
- **Dataset**: Wine Quality Dataset from UCI Repository (6,497 samples, 11 features)
- **Target**: Wine quality scores (3-9 scale)
- **Visualizations**: 
  - Distribution plots of wine quality
  - Separate correlation heatmap showing relationships between chemical properties
  - Box plots and scatter plots of key features
  - Feature correlation analysis

### 2. Pre-processing
- **Data Cleaning**: No missing values found in the dataset
- **Outlier Treatment**: IQR method used to cap outliers instead of removing them
- **Feature Engineering**: 
  - Created `alcohol_density_ratio` feature combining alcohol content and density
  - Applied domain knowledge to engineer meaningful features
- **Data Scaling**: StandardScaler applied for distance-based algorithms (Linear Regression, KNN)

### 3. Algorithm 1: Linear and Neighbor-Based Models
- **Linear Regression**
  - Implements gradient descent optimization concepts
  - Provides interpretable baseline model
  - R² Score: 0.275
  
- **K-Nearest Neighbors**
  - Non-parametric approach handling non-linear relationships
  - Optimal k=10 found through hyperparameter tuning
  - R² Score: 0.346
  
- **Bagging Ensemble**
  - Combines multiple linear regression models
  - Reduces variance through bootstrap aggregating
  - R² Score: 0.275

### 4. Algorithm 2: Decision Tree Models
- **Decision Tree Regressor**
  - Implements attribute tests and information gain concepts
  - Addresses overfitting vs. generalization tradeoff
  - Hyperparameter tuning for optimal depth and split criteria
  - R² Score: 0.259
  
- **Random Forest Regressor** (Ensemble Learning)
  - **BEST PERFORMING MODEL** with R² Score: 0.431
  - Combines multiple decision trees using bagging
  - Provides feature importance rankings
  - Most important feature: `alcohol_density_ratio` (34.6% importance)

### 5. Experiments and Error Analysis
- **Cross-validation**: 5-fold CV used for model selection
- **Metrics**: R², MSE, MAE for comprehensive evaluation
- **Overfitting Analysis**: 
  - Random Forest shows some overfitting (Train R²: 0.728, Test R²: 0.431)
  - Linear models show good generalization
  - KNN and Decision Tree show moderate overfitting

### 6. Model Comparison
- **Performance Ranking**:
  1. Random Forest (R² = 0.431, MAE = 0.494)
  2. K-Nearest Neighbors (R² = 0.346, MAE = 0.536)
  3. Linear Regression (R² = 0.275, MAE = 0.563)
  4. Bagging Regressor (R² = 0.275, MAE = 0.562)
  5. Decision Tree (R² = 0.259, MAE = 0.567)

### 7. Result Analysis and Future Improvements

**Key Findings**:
- Alcohol content and density ratio is the most predictive feature
- Ensemble methods effectively reduce overfitting compared to single decision trees
- Non-linear models (Random Forest, KNN) outperform linear approaches
- Average prediction error: ~0.5 quality points on 10-point scale

**Future Improvements**:
1. Apply boosting techniques and other ensemble methods
2. Implement Support Vector Machines for regression
3. Enhanced feature selection methods
4. Advanced cross-validation strategies
5. Model interpretability and trust analysis

## Files Generated
- `exploratory_data_analysis.png`: Comprehensive EDA visualizations
- `correlation_matrix.png`: Large, readable correlation heatmap
- `model_comparison_analysis.png`: Model performance comparison plots
- `decision_tree_visualization.png`: Decision tree structure diagram

## Technical Implementation
- **Programming Language**: Python
- **Libraries**: pandas, numpy, scikit-learn, matplotlib, seaborn
- **Algorithms**: Linear Regression, Decision Trees, K-NN, Ensemble Learning
- **Evaluation**: Cross-validation, train/test split, multiple metrics
- **Visualization**: Professional plots for all analysis components

## Execution
Run the complete analysis:
```bash
python final.py
```

This generates all required visualizations and provides comprehensive output covering all project requirements.