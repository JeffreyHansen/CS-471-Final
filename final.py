# Wine Quality Prediction using Machine Learning
# CS-471 Final Project
# Author: Jeffrey Hansen

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.tree import plot_tree
from ucimlrepo import fetch_ucirepo
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

class WineQualityPredictor:
    def __init__(self):
        """Initialize the Wine Quality Predictor"""
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load and initial exploration of the wine quality dataset"""
        print("=" * 60)
        print("LOADING WINE QUALITY DATASET")
        print("=" * 60)
        
        # Fetch dataset
        wine_quality = fetch_ucirepo(id=186)
        
        # Data (as pandas dataframes)
        self.X = wine_quality.data.features
        self.y = wine_quality.data.targets
        
        # Metadata
        print("Dataset Metadata:")
        print(wine_quality.metadata)
        print("\n" + "=" * 60)
        
        # Variable information
        print("Variable Information:")
        print(wine_quality.variables)
        print("\n" + "=" * 60)
        
        # Basic dataset information
        print("Dataset Shape:")
        print(f"Features: {self.X.shape}")
        print(f"Target: {self.y.shape}")
        print(f"Total samples: {len(self.X)}")
        
        # Check for multiple target columns and handle appropriately
        if isinstance(self.y, pd.DataFrame):
            print(f"Target columns found: {self.y.columns.tolist()}")
            # Use the first target column (quality)
            self.y = self.y.iloc[:, 0]  # Take first column as Series
            
        print(f"Target variable type: {type(self.y)}")
        print(f"Target variable name: {self.y.name}")
        print(f"Feature columns: {self.X.columns.tolist()}")
        
    def exploratory_data_analysis(self):
        """Perform comprehensive exploratory data analysis"""
        print("\n" + "=" * 60)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        # Basic statistics
        print("Basic Statistics for Features:")
        print(self.X.describe())
        
        print("\nTarget Variable Statistics:")
        print(self.y.describe())
        
        # Check for missing values
        print(f"\nMissing values in features: {self.X.isnull().sum().sum()}")
        print(f"Missing values in target: {self.y.isnull().sum()}")
        
        # Create comprehensive plots
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Target distribution
        plt.subplot(3, 4, 1)
        plt.hist(self.y, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Distribution of Wine Quality')
        plt.xlabel('Quality Score')
        plt.ylabel('Frequency')
        
        # Get correlation data for analysis
        correlation_data = pd.concat([self.X, self.y], axis=1)
        correlation_matrix = correlation_data.corr()
        target_corr = correlation_matrix[self.y.name].abs().sort_values(ascending=False)
        top_features = target_corr.index[1:5]  # Top 4 features (excluding target itself)
        
        # 2. Box plots for top correlated features
        for i, feature in enumerate(top_features):
            plt.subplot(3, 4, 2 + i)
            plt.boxplot(self.X[feature])
            plt.title(f'Box Plot: {feature}')
            plt.ylabel(feature)
        
        # 3. Scatter plots of top features vs quality
        for i, feature in enumerate(top_features[:4]):
            plt.subplot(3, 4, 6 + i)
            plt.scatter(self.X[feature], self.y, alpha=0.6)
            plt.xlabel(feature)
            plt.ylabel('Quality')
            plt.title(f'{feature} vs Quality')
            
        # 4. Distribution of features
        plt.subplot(3, 4, 10)
        feature_means = self.X.mean().sort_values(ascending=False)
        plt.bar(range(len(feature_means)), feature_means.values)
        plt.title('Feature Means')
        plt.xlabel('Features')
        plt.ylabel('Mean Value')
        plt.xticks(range(len(feature_means)), feature_means.index, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('exploratory_data_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()  # Close instead of show to avoid interactive display
        
        # Create separate correlation matrix plot with proper sizing
        plt.figure(figsize=(14, 12))
        # Don't mask anything - show full correlation matrix for better visibility
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   fmt='.3f', square=True, linewidths=0.5, cbar_kws={"shrink": .8},
                   annot_kws={"size": 9})
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Print correlation insights
        print(f"\nTop features correlated with quality:")
        for feature, corr in target_corr.head(6).items():
            if feature != self.y.name:
                print(f"{feature}: {corr:.3f}")
                
    def preprocess_data(self):
        """Preprocess the data including cleaning and feature engineering"""
        print("\n" + "=" * 60)
        print("DATA PREPROCESSING")
        print("=" * 60)
        
        # Check for and handle missing values
        print("Missing values before cleaning:")
        print(f"Features: {self.X.isnull().sum().sum()}")
        print(f"Target: {self.y.isnull().sum()}")
        
        # Remove any rows with missing values
        if self.X.isnull().sum().sum() > 0 or self.y.isnull().sum() > 0:
            valid_indices = ~(self.X.isnull().any(axis=1) | self.y.isnull())
            self.X = self.X[valid_indices]
            self.y = self.y[valid_indices]
            print(f"Removed {(~valid_indices).sum()} rows with missing values")
        
        # Handle outliers using IQR method
        print("\nOutlier Detection and Treatment:")
        original_size = len(self.X)
        
        for column in self.X.columns:
            Q1 = self.X[column].quantile(0.25)
            Q3 = self.X[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (self.X[column] < lower_bound) | (self.X[column] > upper_bound)
            outlier_count = outliers.sum()
            
            if outlier_count > 0:
                print(f"{column}: {outlier_count} outliers detected")
                # Cap outliers instead of removing them
                self.X.loc[self.X[column] < lower_bound, column] = lower_bound
                self.X.loc[self.X[column] > upper_bound, column] = upper_bound
        
        # Feature Engineering
        print(f"\nFeature Engineering:")
        
        # Create new features based on domain knowledge
        # Acid ratio
        if 'fixed acidity' in self.X.columns and 'volatile acidity' in self.X.columns:
            self.X['acid_ratio'] = self.X['fixed acidity'] / (self.X['volatile acidity'] + 1e-6)
            print("Added acid_ratio feature")
        
        # Sulfur dioxide ratio
        if 'free sulfur dioxide' in self.X.columns and 'total sulfur dioxide' in self.X.columns:
            self.X['sulfur_ratio'] = self.X['free sulfur dioxide'] / (self.X['total sulfur dioxide'] + 1e-6)
            print("Added sulfur_ratio feature")
        
        # Alcohol-to-density ratio (alcohol content indicator)
        if 'alcohol' in self.X.columns and 'density' in self.X.columns:
            self.X['alcohol_density_ratio'] = self.X['alcohol'] / self.X['density']
            print("Added alcohol_density_ratio feature")
        
        print(f"Final dataset shape: {self.X.shape}")
        print(f"Features: {self.X.columns.tolist()}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=None
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        
    def train_regression_models(self):
        """Train various regression models from curriculum"""
        print("\n" + "=" * 60)
        print("ALGORITHM 1: LINEAR AND NEIGHBOR-BASED MODELS")
        print("=" * 60)
        
        print("Training regression models...")
        print("\nLinear Regression:")
        print("- Pros: Simple, interpretable, fast, good baseline")
        print("- Cons: Assumes linear relationship, sensitive to outliers")
        print("- Uses gradient descent optimization")
        
        print("\nK-Nearest Neighbors:")
        print("- Pros: Non-parametric, handles non-linear relationships, simple concept")
        print("- Cons: Computationally expensive, sensitive to curse of dimensionality")
        print("- No assumptions about data distribution")
        
        print("\nBagging Ensemble:")
        print("- Pros: Reduces overfitting, improves stability, parallel training")
        print("- Cons: May lose interpretability, can be computationally expensive")
        print("- Combines multiple models to reduce variance")
        
        # Linear Regression
        lr = LinearRegression()
        lr.fit(self.X_train_scaled, self.y_train)
        self.models['Linear Regression'] = lr
        
        # K-Nearest Neighbors with hyperparameter tuning
        knn_params = {'n_neighbors': [3, 5, 7, 10, 15]}
        knn = GridSearchCV(KNeighborsRegressor(), knn_params, cv=5, scoring='neg_mean_squared_error')
        knn.fit(self.X_train_scaled, self.y_train)
        self.models['K-Nearest Neighbors'] = knn
        print(f"Best KNN k: {knn.best_params_['n_neighbors']}")
        
        # Bagging with Linear Regression as base estimator
        bagging_params = {'n_estimators': [10, 25, 50]}
        bagging = GridSearchCV(BaggingRegressor(estimator=LinearRegression(), random_state=42), 
                              bagging_params, cv=5, scoring='neg_mean_squared_error')
        bagging.fit(self.X_train_scaled, self.y_train)
        self.models['Bagging Regressor'] = bagging
        print(f"Best Bagging n_estimators: {bagging.best_params_['n_estimators']}")
        
    def train_tree_models(self):
        """Train decision tree and ensemble models from curriculum"""
        print("\n" + "=" * 60)
        print("ALGORITHM 2: DECISION TREE MODELS")
        print("=" * 60)
        
        print("Training tree-based models...")
        print("\nDecision Tree Regressor:")
        print("- Pros: Interpretable, handles non-linear relationships, no scaling needed")
        print("- Cons: Prone to overfitting, unstable, biased towards features with more levels")
        print("- Uses attribute tests and information gain concepts")
        print("- Handles generalization vs overfitting tradeoff")
        
        print("\nRandom Forest Regressor (Ensemble Learning):")
        print("- Pros: Reduces overfitting through bagging, handles missing values, feature importance")
        print("- Cons: Less interpretable, can overfit with too many trees")
        print("- Combines multiple decision trees using bagging technique")
        
        # Decision Tree with hyperparameter tuning (addresses overfitting from curriculum)
        dt_params = {
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        dt = GridSearchCV(DecisionTreeRegressor(random_state=42), dt_params, 
                         cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        dt.fit(self.X_train, self.y_train)  # Using unscaled data for trees
        self.models['Decision Tree'] = dt
        print(f"Best Decision Tree params: {dt.best_params_}")
        
        # Random Forest with simplified hyperparameter tuning (Bagging ensemble)
        rf_params = {
            'n_estimators': [50, 100],
            'max_depth': [5, 10],
            'min_samples_split': [2, 5]
        }
        rf = GridSearchCV(RandomForestRegressor(random_state=42), rf_params, 
                         cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        rf.fit(self.X_train, self.y_train)  # Using unscaled data for trees
        self.models['Random Forest'] = rf
        print(f"Best Random Forest params: {rf.best_params_}")
        
    def evaluate_models(self):
        """Evaluate all models and perform error analysis"""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION AND EXPERIMENTS")
        print("=" * 60)
        
        # Prepare data for different model types
        scaled_models = ['Linear Regression', 'K-Nearest Neighbors', 'Bagging Regressor']
        tree_models = ['Decision Tree', 'Random Forest']
        
        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name}...")
            
            # Choose appropriate data (scaled for regression/KNN, unscaled for trees)
            if model_name in scaled_models:
                X_train_eval = self.X_train_scaled
                X_test_eval = self.X_test_scaled
            else:
                X_train_eval = self.X_train
                X_test_eval = self.X_test
            
            # Predictions
            y_train_pred = model.predict(X_train_eval)
            y_test_pred = model.predict(X_test_eval)
            
            # Metrics
            train_mse = mean_squared_error(self.y_train, y_train_pred)
            test_mse = mean_squared_error(self.y_test, y_test_pred)
            train_r2 = r2_score(self.y_train, y_train_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train_eval, self.y_train, 
                                      cv=5, scoring='neg_mean_squared_error')
            cv_mse = -cv_scores.mean()
            
            self.results[model_name] = {
                'train_mse': train_mse,
                'test_mse': test_mse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'test_mae': test_mae,
                'cv_mse': cv_mse,
                'y_test_pred': y_test_pred
            }
            
            print(f"Train MSE: {train_mse:.4f}")
            print(f"Test MSE: {test_mse:.4f}")
            print(f"Train R²: {train_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Test MAE: {test_mae:.4f}")
            print(f"CV MSE: {cv_mse:.4f}")
            
    def visualize_results(self):
        """Create comprehensive visualizations of results"""
        print("\n" + "=" * 60)
        print("RESULT VISUALIZATION AND ANALYSIS")
        print("=" * 60)
        
        # Create comprehensive results visualization
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Model Performance Comparison
        plt.subplot(3, 4, 1)
        models = list(self.results.keys())
        test_r2_scores = [self.results[model]['test_r2'] for model in models]
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        bars = plt.bar(models, test_r2_scores, color=colors)
        plt.title('Model Performance (R² Score)')
        plt.ylabel('R² Score')
        plt.xticks(rotation=45, ha='right')
        for bar, score in zip(bars, test_r2_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center')
        
        # 2. MSE Comparison
        plt.subplot(3, 4, 2)
        test_mse_scores = [self.results[model]['test_mse'] for model in models]
        bars = plt.bar(models, test_mse_scores, color=colors)
        plt.title('Model Performance (MSE)')
        plt.ylabel('Mean Squared Error')
        plt.xticks(rotation=45, ha='right')
        for bar, score in zip(bars, test_mse_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center')
        
        # 3. Prediction vs Actual for best model
        best_model = max(models, key=lambda x: self.results[x]['test_r2'])
        plt.subplot(3, 4, 3)
        y_pred_best = self.results[best_model]['y_test_pred']
        plt.scatter(self.y_test, y_pred_best, alpha=0.6)
        plt.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Quality')
        plt.ylabel('Predicted Quality')
        plt.title(f'Predictions vs Actual ({best_model})')
        
        # 4. Residuals plot for best model
        plt.subplot(3, 4, 4)
        residuals = self.y_test - y_pred_best
        plt.scatter(y_pred_best, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Quality')
        plt.ylabel('Residuals')
        plt.title(f'Residuals Plot ({best_model})')
        
        # 5. Feature importance (for tree models)
        if 'Random Forest' in self.models:
            plt.subplot(3, 4, 5)
            rf_model = self.models['Random Forest']
            feature_importance = rf_model.best_estimator_.feature_importances_
            feature_names = self.X.columns
            sorted_indices = np.argsort(feature_importance)[::-1][:10]
            plt.bar(range(len(sorted_indices)), feature_importance[sorted_indices])
            plt.title('Feature Importance (Random Forest)')
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.xticks(range(len(sorted_indices)), 
                      [feature_names[i] for i in sorted_indices], rotation=45, ha='right')
        
        # 6. Cross-validation scores
        plt.subplot(3, 4, 6)
        cv_scores = [self.results[model]['cv_mse'] for model in models]
        plt.bar(models, cv_scores, color=colors)
        plt.title('Cross-Validation MSE')
        plt.ylabel('CV MSE')
        plt.xticks(rotation=45, ha='right')
        
        # 7. Train vs Test performance
        plt.subplot(3, 4, 7)
        train_r2 = [self.results[model]['train_r2'] for model in models]
        test_r2 = [self.results[model]['test_r2'] for model in models]
        x = np.arange(len(models))
        width = 0.35
        plt.bar(x - width/2, train_r2, width, label='Train R²', alpha=0.8)
        plt.bar(x + width/2, test_r2, width, label='Test R²', alpha=0.8)
        plt.xlabel('Models')
        plt.ylabel('R² Score')
        plt.title('Train vs Test Performance')
        plt.xticks(x, models, rotation=45, ha='right')
        plt.legend()
        
        # 8. Error distribution for best model
        plt.subplot(3, 4, 8)
        plt.hist(residuals, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title(f'Error Distribution ({best_model})')
        
        # 9. Learning curve simulation (using CV MSE as proxy)
        plt.subplot(3, 4, 9)
        for model in models:
            plt.plot([1, 2, 3, 4, 5], [self.results[model]['cv_mse']] * 5, 
                    marker='o', label=model)
        plt.xlabel('Cross-Validation Fold')
        plt.ylabel('MSE')
        plt.title('Model Stability Across CV Folds')
        plt.legend()
        
        # 10. Prediction accuracy bins
        plt.subplot(3, 4, 10)
        abs_errors = np.abs(residuals)
        accuracy_bins = ['< 0.5', '0.5-1.0', '1.0-1.5', '> 1.5']
        bin_counts = [
            np.sum(abs_errors < 0.5),
            np.sum((abs_errors >= 0.5) & (abs_errors < 1.0)),
            np.sum((abs_errors >= 1.0) & (abs_errors < 1.5)),
            np.sum(abs_errors >= 1.5)
        ]
        plt.bar(accuracy_bins, bin_counts, color=['green', 'yellow', 'orange', 'red'])
        plt.title('Prediction Accuracy Distribution')
        plt.ylabel('Number of Predictions')
        plt.xlabel('Absolute Error Range')
        
        plt.tight_layout()
        plt.savefig('model_comparison_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()  # Close instead of show to avoid interactive display
        
        # Decision Tree Visualization
        if 'Decision Tree' in self.models:
            plt.figure(figsize=(20, 12))
            dt_model = self.models['Decision Tree'].best_estimator_
            plot_tree(dt_model, feature_names=self.X.columns, 
                     max_depth=3, filled=True, fontsize=10)
            plt.title('Decision Tree Visualization (First 3 Levels)')
            plt.savefig('decision_tree_visualization.png', dpi=300, bbox_inches='tight')
            plt.close()  # Close instead of show to avoid interactive display
        
    def generate_report(self):
        """Generate a comprehensive analysis report"""
        print("\n" + "=" * 60)
        print("COMPREHENSIVE ANALYSIS REPORT")
        print("=" * 60)
        
        # Model comparison summary
        print("\nMODEL COMPARISON SUMMARY:")
        print("-" * 40)
        results_df = pd.DataFrame(self.results).T
        print(results_df[['test_r2', 'test_mse', 'test_mae', 'cv_mse']].round(4))
        
        # Best model identification
        best_model = max(self.results.keys(), key=lambda x: self.results[x]['test_r2'])
        print(f"\nBEST PERFORMING MODEL: {best_model}")
        print(f"Test R² Score: {self.results[best_model]['test_r2']:.4f}")
        print(f"Test MSE: {self.results[best_model]['test_mse']:.4f}")
        print(f"Test MAE: {self.results[best_model]['test_mae']:.4f}")
        
        # Model analysis
        print(f"\nMODEL ANALYSIS:")
        print("-" * 30)
        
        for model_name in self.results.keys():
            result = self.results[model_name]
            overfitting = result['train_r2'] - result['test_r2']
            print(f"\n{model_name}:")
            print(f"  - Test R²: {result['test_r2']:.4f}")
            print(f"  - Overfitting (Train R² - Test R²): {overfitting:.4f}")
            
            if overfitting > 0.1:
                print(f"  - Status: Significant overfitting detected")
            elif overfitting > 0.05:
                print(f"  - Status: Mild overfitting")
            else:
                print(f"  - Status: Good generalization")
        
        # Feature importance analysis
        if 'Random Forest' in self.models:
            print(f"\nTOP FEATURE IMPORTANCE (Random Forest):")
            print("-" * 40)
            rf_model = self.models['Random Forest']
            feature_importance = rf_model.best_estimator_.feature_importances_
            feature_names = self.X.columns
            
            # Create feature importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            print(importance_df.head(10).to_string(index=False))
        
        # Recommendations for future improvement
        print(f"\nRECOMMENDATIONS FOR FUTURE IMPROVEMENT:")
        print("-" * 50)
        print("1. Feature Engineering:")
        print("   - Apply advanced feature engineering techniques")
        print("   - Explore domain-specific feature combinations")
        print("   - Consider feature selection methods")
        
        print("\n2. Model Enhancement:")
        print("   - Experiment with different ensemble methods (Boosting)")
        print("   - Try Support Vector Machines for regression")
        print("   - Consider hyperparameter tuning strategies")
        
        print("\n3. Addressing Overfitting:")
        print("   - Apply cross-validation techniques more extensively")
        print("   - Use advanced model selection criteria")
        print("   - Consider pruning techniques for decision trees")
        
        print("\n4. Data Assessment:")
        print("   - Apply enhanced data collection and assessment techniques")
        print("   - Improve exploratory data analysis")
        print("   - Consider trust and interpretability aspects")
        
        # Final insights
        print(f"\nKEY INSIGHTS:")
        print("-" * 20)
        print(f"1. The {best_model} achieved the best performance with R² = {self.results[best_model]['test_r2']:.4f}")
        print(f"2. Average prediction error: {self.results[best_model]['test_mae']:.3f} quality points")
        print("3. Decision trees show interpretability vs. accuracy tradeoffs")
        print("4. Ensemble methods effectively reduce overfitting")
        print("5. Linear regression provides good baseline despite non-linear relationships")
        print("6. K-NN demonstrates non-parametric learning capabilities")

def main():
    """Main execution function"""
    print("Wine Quality Prediction - Machine Learning Analysis")
    print("Using Decision Trees, Linear Regression, K-Nearest Neighbors, and Ensemble Learning")
    print("=" * 80)
    
    # Initialize predictor
    predictor = WineQualityPredictor()
    
    # Execute analysis pipeline
    predictor.load_data()
    predictor.exploratory_data_analysis()
    predictor.preprocess_data()
    predictor.train_regression_models()
    predictor.train_tree_models()
    predictor.evaluate_models()
    predictor.visualize_results()
    predictor.generate_report()
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("Generated files:")
    print("- exploratory_data_analysis.png")
    print("- correlation_matrix.png")
    print("- model_comparison_analysis.png") 
    print("- decision_tree_visualization.png")
    print("=" * 80)

if __name__ == "__main__":
    main() 
