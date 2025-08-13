# advanced_data_analysis_tools.py

import subprocess
import sys
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from contextlib import redirect_stdout, redirect_stderr
from typing import List, Optional, Type, Dict, Any, Union, Tuple
from pydantic import BaseModel, Field, PrivateAttr, validator
from crewai.tools import BaseTool
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, classification_report
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from scipy import stats
from scipy.stats import chi2_contingency
import warnings
import logging
from datetime import datetime
import json

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)

# Enhanced Schema definitions with validation
class DataProfilerSchema(BaseModel):
    """Enhanced schema for DataProfiler tool with validation"""
    data_variable_name: str = Field(description="Name of the pandas DataFrame variable to profile")
    include_advanced_stats: bool = Field(default=True, description="Include advanced statistical measures")
    generate_recommendations: bool = Field(default=True, description="Generate data quality recommendations")
    
    @validator('data_variable_name')
    def validate_variable_name(cls, v):
        if not v or not isinstance(v, str):
            raise ValueError("data_variable_name must be a non-empty string")
        return v

class AdvancedVisualizationSchema(BaseModel):
    """Schema for Advanced Visualization with ML-ready plots"""
    data_variable_name: str = Field(description="Name of the pandas DataFrame variable")
    plot_type: str = Field(description="Type: pairplot, distribution_grid, correlation_network, outlier_plot, time_series, feature_importance")
    target_column: Optional[str] = Field(default=None, description="Target column for supervised learning plots")
    max_features: int = Field(default=20, description="Maximum number of features to include")
    figsize: Tuple[int, int] = Field(default=(15, 10), description="Figure size as (width, height)")

class MLAnalysisSchema(BaseModel):
    """Schema for Machine Learning Analysis"""
    data_variable_name: str = Field(description="Name of the pandas DataFrame variable")
    analysis_type: str = Field(description="Type: regression, classification, clustering, dimensionality_reduction")
    target_column: Optional[str] = Field(default=None, description="Target variable for supervised learning")
    test_size: float = Field(default=0.2, description="Test set proportion")
    random_state: int = Field(default=42, description="Random state for reproducibility")

class DataQualityAuditorSchema(BaseModel):
    """Schema for comprehensive data quality assessment"""
    data_variable_name: str = Field(description="Name of the pandas DataFrame variable")
    quality_checks: List[str] = Field(
        default=["completeness", "uniqueness", "validity", "consistency", "accuracy"],
        description="Quality dimensions to check"
    )
    generate_remediation_plan: bool = Field(default=True, description="Generate data remediation recommendations")

class FeatureEngineeringSchema(BaseModel):
    """Schema for automated feature engineering"""
    data_variable_name: str = Field(description="Name of the pandas DataFrame variable")
    operations: List[str] = Field(
        default=["encoding", "scaling", "interaction", "polynomial", "binning"],
        description="Feature engineering operations to perform"
    )
    target_column: Optional[str] = Field(default=None, description="Target column for feature selection")

# Advanced Tool Implementations

class AdvancedDataProfiler(BaseTool):
    name: str = "AdvancedDataProfiler"
    description: str = (
        "Comprehensive data profiling with advanced statistics, data quality assessment, "
        "and ML-readiness evaluation. Includes distribution analysis, data relationships, "
        "and automated recommendations for data preprocessing."
    )
    args_schema: Type[BaseModel] = DataProfilerSchema
    _execution_namespace: Dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(self, namespace: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if namespace is not None:
            self._execution_namespace = namespace

    def _calculate_data_quality_score(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate comprehensive data quality metrics"""
        metrics = {}
        
        # Completeness
        completeness = (1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
        metrics['completeness'] = completeness
        
        # Uniqueness (average uniqueness across columns)
        uniqueness_scores = []
        for col in df.columns:
            unique_ratio = df[col].nunique() / len(df) if len(df) > 0 else 0
            uniqueness_scores.append(min(unique_ratio * 100, 100))
        metrics['uniqueness'] = np.mean(uniqueness_scores)
        
        # Consistency (data type consistency)
        type_consistency = 100  # Start with perfect score
        for col in df.select_dtypes(include=['object']).columns:
            try:
                pd.to_numeric(df[col], errors='raise')
                # If conversion succeeds, penalize for inconsistent typing
                type_consistency -= 5
            except:
                pass
        metrics['consistency'] = max(type_consistency, 0)
        
        # Overall quality score
        metrics['overall_quality'] = np.mean(list(metrics.values()))
        
        return metrics

    def _generate_ml_readiness_assessment(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess dataset readiness for machine learning"""
        assessment = {
            'sample_size': {
                'count': len(df),
                'adequate': len(df) >= 1000,
                'recommendation': 'Good sample size' if len(df) >= 1000 else 'Consider collecting more data'
            },
            'feature_count': {
                'count': len(df.columns),
                'feature_to_sample_ratio': len(df.columns) / len(df) if len(df) > 0 else 0
            },
            'missing_data': {
                'percentage': (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100,
                'critical_columns': df.columns[df.isnull().mean() > 0.5].tolist()
            },
            'categorical_features': {
                'count': len(df.select_dtypes(include=['object']).columns),
                'high_cardinality': [col for col in df.select_dtypes(include=['object']).columns 
                                   if df[col].nunique() > 50]
            },
            'numerical_features': {
                'count': len(df.select_dtypes(include=[np.number]).columns),
                'skewed_features': []
            }
        }
        
        # Check for skewed numerical features
        for col in df.select_dtypes(include=[np.number]).columns:
            if abs(df[col].skew()) > 2:
                assessment['numerical_features']['skewed_features'].append(col)
        
        return assessment

    def _run(self, data_variable_name: str, include_advanced_stats: bool = True, 
            generate_recommendations: bool = True) -> str:
        try:
            if data_variable_name not in self._execution_namespace:
                return f"Error: DataFrame '{data_variable_name}' not found in namespace"
            
            df = self._execution_namespace[data_variable_name]
            
            if not isinstance(df, pd.DataFrame):
                return f"Error: '{data_variable_name}' is not a pandas DataFrame"

            report = []
            report.append("=" * 60)
            report.append("ADVANCED DATA PROFILING REPORT")
            report.append("=" * 60)
            
            # Basic Information
            report.append(f"\n📊 DATASET OVERVIEW")
            report.append(f"Shape: {df.shape} (rows × columns)")
            report.append(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            report.append(f"Total Data Points: {df.shape[0] * df.shape[1]:,}")
            
            # Data Quality Assessment
            quality_metrics = self._calculate_data_quality_score(df)
            report.append(f"\n🎯 DATA QUALITY METRICS")
            report.append(f"Overall Quality Score: {quality_metrics['overall_quality']:.1f}/100")
            report.append(f"Completeness: {quality_metrics['completeness']:.1f}%")
            report.append(f"Uniqueness: {quality_metrics['uniqueness']:.1f}%")
            report.append(f"Consistency: {quality_metrics['consistency']:.1f}%")
            
            # Column Analysis
            report.append(f"\n📋 DETAILED COLUMN ANALYSIS")
            for col in df.columns:
                dtype = str(df[col].dtype)
                unique_count = df[col].nunique()
                null_count = df[col].isnull().sum()
                null_pct = (null_count / len(df)) * 100
                
                # Additional metrics
                if pd.api.types.is_numeric_dtype(df[col]):
                    skewness = df[col].skew()
                    kurtosis = df[col].kurtosis()
                    outlier_info = f" | Skew: {skewness:.2f} | Kurt: {kurtosis:.2f}"
                else:
                    mode_freq = df[col].value_counts().iloc[0] if len(df[col].value_counts()) > 0 else 0
                    mode_pct = (mode_freq / len(df)) * 100
                    outlier_info = f" | Mode freq: {mode_pct:.1f}%"
                
                report.append(f"{col}: {dtype} | Unique: {unique_count:,} | Nulls: {null_count} ({null_pct:.1f}%){outlier_info}")
            
            if include_advanced_stats:
                # Advanced Statistical Analysis
                report.append(f"\n📈 ADVANCED STATISTICAL ANALYSIS")
                
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    report.append("\nNumerical Features Summary:")
                    for col in numeric_cols:
                        col_data = df[col].dropna()
                        if len(col_data) > 0:
                            report.append(f"\n{col}:")
                            report.append(f"  Range: [{col_data.min():.4f}, {col_data.max():.4f}]")
                            report.append(f"  IQR: {col_data.quantile(0.75) - col_data.quantile(0.25):.4f}")
                            report.append(f"  CV: {(col_data.std() / col_data.mean()):.4f}" if col_data.mean() != 0 else "  CV: undefined")
                            
                            # Distribution assessment
                            _, p_value = stats.normaltest(col_data) if len(col_data) > 8 else (0, 1)
                            distribution = "Normal" if p_value > 0.05 else "Non-normal"
                            report.append(f"  Distribution: {distribution} (p={p_value:.4f})")
                
                # Correlation insights
                if len(numeric_cols) > 1:
                    corr_matrix = df[numeric_cols].corr()
                    high_corr_pairs = []
                    for i in range(len(corr_matrix.columns)):
                        for j in range(i+1, len(corr_matrix.columns)):
                            corr_val = corr_matrix.iloc[i, j]
                            if abs(corr_val) > 0.7:
                                high_corr_pairs.append(f"{corr_matrix.columns[i]} ↔ {corr_matrix.columns[j]}: {corr_val:.3f}")
                    
                    if high_corr_pairs:
                        report.append(f"\n🔗 STRONG CORRELATIONS (|r| > 0.7):")
                        for pair in high_corr_pairs:
                            report.append(f"  {pair}")
            
            # ML Readiness Assessment
            if generate_recommendations:
                ml_assessment = self._generate_ml_readiness_assessment(df)
                report.append(f"\n🤖 MACHINE LEARNING READINESS")
                report.append(f"Sample Size: {ml_assessment['sample_size']['count']:,} - {ml_assessment['sample_size']['recommendation']}")
                report.append(f"Feature Count: {ml_assessment['feature_count']['count']}")
                report.append(f"Feature-to-Sample Ratio: {ml_assessment['feature_count']['feature_to_sample_ratio']:.4f}")
                
                if ml_assessment['missing_data']['critical_columns']:
                    report.append(f"⚠️  Critical missing data in: {ml_assessment['missing_data']['critical_columns']}")
                
                if ml_assessment['categorical_features']['high_cardinality']:
                    report.append(f"⚠️  High cardinality features: {ml_assessment['categorical_features']['high_cardinality']}")
                
                if ml_assessment['numerical_features']['skewed_features']:
                    report.append(f"⚠️  Highly skewed features: {ml_assessment['numerical_features']['skewed_features']}")
                
                # Recommendations
                report.append(f"\n💡 RECOMMENDATIONS")
                recommendations = []
                
                if ml_assessment['missing_data']['percentage'] > 10:
                    recommendations.append("Consider imputation strategies for missing data")
                
                if ml_assessment['categorical_features']['high_cardinality']:
                    recommendations.append("Apply dimensionality reduction or encoding for high-cardinality categorical features")
                
                if ml_assessment['numerical_features']['skewed_features']:
                    recommendations.append("Apply transformations (log, box-cox) to skewed numerical features")
                
                if quality_metrics['overall_quality'] < 80:
                    recommendations.append("Implement data quality improvements before modeling")
                
                if len(recommendations) == 0:
                    recommendations.append("Dataset appears well-prepared for machine learning tasks")
                
                for i, rec in enumerate(recommendations, 1):
                    report.append(f"{i}. {rec}")
            
            return "\n".join(report)
            
        except Exception as e:
            return f"Error in advanced data profiling: {str(e)}\nPlease check if the DataFrame exists and is properly formatted."

class AdvancedVisualizationGenerator(BaseTool):
    name: str = "AdvancedVisualizationGenerator"
    description: str = (
        "Creates sophisticated visualizations including pairplots, distribution grids, "
        "correlation networks, outlier plots, time series analysis, and feature importance charts. "
        "Optimized for exploratory data analysis and machine learning insights."
    )
    args_schema: Type[BaseModel] = AdvancedVisualizationSchema
    _execution_namespace: Dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(self, namespace: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if namespace is not None:
            self._execution_namespace = namespace

    def _create_pairplot(self, df: pd.DataFrame, target_column: str = None, max_features: int = 10) -> None:
        """Create an advanced pairplot with target highlighting"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:max_features]
        
        if len(numeric_cols) < 2:
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'Insufficient numeric columns for pairplot\n(minimum 2 required)', 
                    ha='center', va='center', fontsize=16)
            plt.axis('off')
            return
        
        plot_df = df[numeric_cols].copy()
        
        if target_column and target_column in df.columns:
            plot_df['target'] = df[target_column]
            if pd.api.types.is_numeric_dtype(df[target_column]):
                # For numeric targets, create bins
                plot_df['target_binned'] = pd.cut(plot_df['target'], bins=5, labels=['Low', 'Med-Low', 'Med', 'Med-High', 'High'])
                hue_col = 'target_binned'
            else:
                hue_col = 'target'
            
            sns.pairplot(plot_df, hue=hue_col, diag_kind='hist', plot_kws={'alpha': 0.6})
        else:
            sns.pairplot(plot_df, diag_kind='hist', plot_kws={'alpha': 0.6})
        
        plt.suptitle('Feature Relationships Pairplot', y=1.02, fontsize=16)
        plt.tight_layout()

    def _create_distribution_grid(self, df: pd.DataFrame, max_features: int = 16) -> None:
        """Create a grid of distribution plots for numerical features"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:max_features]
        
        if len(numeric_cols) == 0:
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'No numeric columns found for distribution analysis', 
                    ha='center', va='center', fontsize=16)
            plt.axis('off')
            return
        
        n_cols = min(4, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        axes = np.array(axes).reshape(-1) if n_rows > 1 or n_cols > 1 else [axes]
        
        for i, col in enumerate(numeric_cols):
            if i < len(axes):
                # Create subplot with histogram and KDE
                axes[i].hist(df[col].dropna(), bins=30, alpha=0.7, density=True, color='skyblue')
                
                # Add KDE if sufficient data
                if df[col].dropna().nunique() > 5:
                    try:
                        sns.kdeplot(data=df[col].dropna(), ax=axes[i], color='red', linewidth=2)
                    except:
                        pass
                
                axes[i].set_title(f'{col}\nSkew: {df[col].skew():.2f}', fontsize=12)
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Density')
                axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Feature Distribution Analysis', fontsize=16)
        plt.tight_layout()

    def _create_correlation_network(self, df: pd.DataFrame) -> None:
        """Create a correlation network visualization"""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'Insufficient numeric columns for correlation analysis', 
                    ha='center', va='center', fontsize=16)
            plt.axis('off')
            return
        
        corr_matrix = numeric_df.corr()
        
        # Create a mask for the upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        plt.figure(figsize=(12, 10))
        
        # Generate a custom diverging colormap
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        
        # Draw the heatmap
        sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   annot=True, fmt='.2f', annot_kws={'size': 8})
        
        plt.title('Feature Correlation Network', fontsize=16, pad=20)
        plt.tight_layout()

    def _create_outlier_plot(self, df: pd.DataFrame, max_features: int = 8) -> None:
        """Create comprehensive outlier analysis plots"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:max_features]
        
        if len(numeric_cols) == 0:
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'No numeric columns found for outlier analysis', 
                    ha='center', va='center', fontsize=16)
            plt.axis('off')
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Box plots
        df[numeric_cols].boxplot(ax=axes[0, 0])
        axes[0, 0].set_title('Box Plots - Outlier Detection')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Z-score based outlier detection
        z_scores = np.abs(stats.zscore(df[numeric_cols].dropna()))
        outliers_zscore = (z_scores > 3).sum(axis=0)
        
        outliers_zscore.plot(kind='bar', ax=axes[0, 1], color='orange')
        axes[0, 1].set_title('Z-Score Outliers (|z| > 3)')
        axes[0, 1].set_ylabel('Number of Outliers')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. IQR based outlier detection
        iqr_outliers = {}
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
            iqr_outliers[col] = len(outliers)
        
        pd.Series(iqr_outliers).plot(kind='bar', ax=axes[1, 0], color='red')
        axes[1, 0].set_title('IQR Outliers')
        axes[1, 0].set_ylabel('Number of Outliers')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Isolation Forest outliers (if sufficient data)
        if len(df) > 10 and len(numeric_cols) > 1:
            try:
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                outliers_iso = iso_forest.fit_predict(df[numeric_cols].dropna())
                outlier_count = (outliers_iso == -1).sum()
                
                axes[1, 1].pie([outlier_count, len(outliers_iso) - outlier_count], 
                              labels=['Outliers', 'Normal'], autopct='%1.1f%%',
                              colors=['red', 'lightblue'])
                axes[1, 1].set_title('Isolation Forest Outliers')
            except:
                axes[1, 1].text(0.5, 0.5, 'Isolation Forest\nanalysis failed', 
                               ha='center', va='center')
                axes[1, 1].set_xlim(0, 1)
                axes[1, 1].set_ylim(0, 1)
        else:
            axes[1, 1].text(0.5, 0.5, 'Insufficient data for\nIsolation Forest', 
                           ha='center', va='center')
            axes[1, 1].set_xlim(0, 1)
            axes[1, 1].set_ylim(0, 1)
        
        plt.suptitle('Comprehensive Outlier Analysis', fontsize=16)
        plt.tight_layout()

    def _run(self, data_variable_name: str, plot_type: str, target_column: str = None, 
            max_features: int = 20, figsize: Tuple[int, int] = (15, 10)) -> str:
        try:
            if data_variable_name not in self._execution_namespace:
                return f"Error: DataFrame '{data_variable_name}' not found"
            
            df = self._execution_namespace[data_variable_name]
            
            plt.style.use('default')
            sns.set_palette("husl")
            plt.rcParams['figure.figsize'] = figsize
            
            if plot_type == "pairplot":
                self._create_pairplot(df, target_column, max_features)
                
            elif plot_type == "distribution_grid":
                self._create_distribution_grid(df, max_features)
                
            elif plot_type == "correlation_network":
                self._create_correlation_network(df)
                
            elif plot_type == "outlier_plot":
                self._create_outlier_plot(df, max_features)
                
            elif plot_type == "time_series":
                # Identify potential date columns
                date_cols = []
                for col in df.columns:
                    if 'date' in col.lower() or 'time' in col.lower():
                        try:
                            pd.to_datetime(df[col])
                            date_cols.append(col)
                        except:
                            pass
                
                if not date_cols:
                    return "No date/time columns found for time series analysis"
                
                numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
                
                fig, axes = plt.subplots(len(numeric_cols), 1, figsize=(15, 4*len(numeric_cols)))
                if len(numeric_cols) == 1:
                    axes = [axes]
                
                for i, col in enumerate(numeric_cols):
                    df_sorted = df.sort_values(date_cols[0])
                    axes[i].plot(pd.to_datetime(df_sorted[date_cols[0]]), df_sorted[col])
                    axes[i].set_title(f'{col} over time')
                    axes[i].set_ylabel(col)
                    axes[i].grid(True, alpha=0.3)
                
                plt.suptitle('Time Series Analysis', fontsize=16)
                plt.tight_layout()
                
            elif plot_type == "feature_importance":
                if target_column is None or target_column not in df.columns:
                    return "Target column required for feature importance analysis"
                
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                feature_cols = [col for col in numeric_cols if col != target_column]
                
                if len(feature_cols) < 2:
                    return "Insufficient numeric features for importance analysis"
                
                X = df[feature_cols].fillna(df[feature_cols].mean())
                y = df[target_column].fillna(df[target_column].mean())
                
                # Use Random Forest for feature importance
                rf = RandomForestRegressor(n_estimators=100, random_state=42)
                rf.fit(X, y)
                
                importance_df = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': rf.feature_importances_
                }).sort_values('importance', ascending=True)
                
                plt.figure(figsize=(10, max(6, len(feature_cols) * 0.4)))
                plt.barh(importance_df['feature'], importance_df['importance'])
                plt.title(f'Feature Importance for {target_column}')
                plt.xlabel('Importance Score')
                plt.tight_layout()
            
            else:
                return f"Unknown plot type: {plot_type}"
            
            plt.show()
            return f"✓ {plot_type.replace('_', ' ').title()} visualization created successfully"
            
        except Exception as e:
            return f"Error creating advanced visualization: {str(e)}"

class MLAnalysisTool(BaseTool):
    name: str = "MLAnalysisTool"
    description: str = (
        "Comprehensive machine learning analysis including regression, classification, "
        "clustering, and dimensionality reduction. Provides model performance metrics, "
        "feature importance, and automated model selection recommendations."
    )
    args_schema: Type[BaseModel] = MLAnalysisSchema
    _execution_namespace: Dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(self, namespace: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if namespace is not None:
            self._execution_namespace = namespace

    def _prepare_data(self, df: pd.DataFrame, target_column: str = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for ML analysis with automatic preprocessing"""
        # Handle missing values
        df_clean = df.copy()
        
        # Fill numeric columns with median
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
        
        # Encode categorical columns
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        le_dict = {}
        for col in categorical_cols:
            if col != target_column:
                le = LabelEncoder()
                df_clean[col] = le.fit_transform(df_clean[col].astype(str))
                le_dict[col] = le
        
        # Separate features and target
        if target_column:
            X = df_clean.drop(columns=[target_column])
            y = df_clean[target_column]
            
            # Encode target if categorical
            if not pd.api.types.is_numeric_dtype(y):
                le_target = LabelEncoder()
                y = le_target.fit_transform(y.astype(str))
                
            return X, y
        else:
            return df_clean, None

    def _regression_analysis(self, X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int) -> str:
        """Perform comprehensive regression analysis"""
        try:
            from sklearn.linear_model import LinearRegression, Ridge, Lasso
            from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            models = {
                'Linear Regression': LinearRegression(),
                'Ridge Regression': Ridge(alpha=1.0),
                'Lasso Regression': Lasso(alpha=1.0),
                'Random Forest': RandomForestRegressor(n_estimators=100, random_state=random_state),
                'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=random_state)
            }
            
            results = []
            results.append("🤖 REGRESSION ANALYSIS RESULTS")
            results.append("=" * 50)
            
            model_performance = {}
            
            for name, model in models.items():
                # Use scaled data for linear models, original for tree-based
                if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                model_performance[name] = {
                    'RMSE': rmse,
                    'MAE': mae,
                    'R²': r2,
                    'MSE': mse
                }
                
                results.append(f"\n📊 {name}:")
                results.append(f"   R² Score: {r2:.4f}")
                results.append(f"   RMSE: {rmse:.4f}")
                results.append(f"   MAE: {mae:.4f}")
                results.append(f"   MSE: {mse:.4f}")
            
            # Best model recommendation
            best_model = max(model_performance.keys(), key=lambda x: model_performance[x]['R²'])
            results.append(f"\n🏆 BEST MODEL: {best_model}")
            results.append(f"   Best R² Score: {model_performance[best_model]['R²']:.4f}")
            
            # Feature importance for best tree-based model
            if 'Random Forest' in models:
                rf_model = RandomForestRegressor(n_estimators=100, random_state=random_state)
                rf_model.fit(X_train, y_train)
                
                feature_importance = pd.DataFrame({
                    'feature': X.columns,
                    'importance': rf_model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                results.append(f"\n🎯 TOP 5 IMPORTANT FEATURES:")
                for i, row in feature_importance.head().iterrows():
                    results.append(f"   {row['feature']}: {row['importance']:.4f}")
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error in regression analysis: {str(e)}"

    def _classification_analysis(self, X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int) -> str:
        """Perform comprehensive classification analysis"""
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
            from sklearn.svm import SVC
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            models = {
                'Logistic Regression': LogisticRegression(random_state=random_state, max_iter=1000),
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=random_state),
                'SVM': SVC(random_state=random_state)
            }
            
            results = []
            results.append("🎯 CLASSIFICATION ANALYSIS RESULTS")
            results.append("=" * 50)
            
            model_performance = {}
            
            for name, model in models.items():
                # Use scaled data for linear models, original for tree-based
                if name in ['Logistic Regression', 'SVM']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                
                # Handle multiclass vs binary classification
                if len(np.unique(y)) > 2:
                    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                else:
                    precision = precision_score(y_test, y_pred, zero_division=0)
                    recall = recall_score(y_test, y_pred, zero_division=0)
                    f1 = f1_score(y_test, y_pred, zero_division=0)
                
                model_performance[name] = {
                    'Accuracy': accuracy,
                    'Precision': precision,
                    'Recall': recall,
                    'F1-Score': f1
                }
                
                results.append(f"\n📊 {name}:")
                results.append(f"   Accuracy: {accuracy:.4f}")
                results.append(f"   Precision: {precision:.4f}")
                results.append(f"   Recall: {recall:.4f}")
                results.append(f"   F1-Score: {f1:.4f}")
            
            # Best model recommendation
            best_model = max(model_performance.keys(), key=lambda x: model_performance[x]['F1-Score'])
            results.append(f"\n🏆 BEST MODEL: {best_model}")
            results.append(f"   Best F1-Score: {model_performance[best_model]['F1-Score']:.4f}")
            
            # Feature importance for Random Forest
            if 'Random Forest' in models:
                rf_model = RandomForestClassifier(n_estimators=100, random_state=random_state)
                rf_model.fit(X_train, y_train)
                
                feature_importance = pd.DataFrame({
                    'feature': X.columns,
                    'importance': rf_model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                results.append(f"\n🎯 TOP 5 IMPORTANT FEATURES:")
                for i, row in feature_importance.head().iterrows():
                    results.append(f"   {row['feature']}: {row['importance']:.4f}")
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error in classification analysis: {str(e)}"

    def _clustering_analysis(self, X: pd.DataFrame, random_state: int) -> str:
        """Perform comprehensive clustering analysis"""
        try:
            from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
            from sklearn.metrics import silhouette_score, calinski_harabasz_score
            
            # Scale features for clustering
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            results = []
            results.append("🔍 CLUSTERING ANALYSIS RESULTS")
            results.append("=" * 50)
            
            # K-Means with different k values
            results.append("\n📊 K-MEANS CLUSTERING:")
            silhouette_scores = {}
            
            for k in range(2, min(11, len(X)//2)):
                kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
                cluster_labels = kmeans.fit_predict(X_scaled)
                
                silhouette_avg = silhouette_score(X_scaled, cluster_labels)
                calinski_score = calinski_harabasz_score(X_scaled, cluster_labels)
                
                silhouette_scores[k] = silhouette_avg
                
                results.append(f"   k={k}: Silhouette={silhouette_avg:.4f}, Calinski-Harabasz={calinski_score:.4f}")
            
            # Best k for K-Means
            best_k = max(silhouette_scores.keys(), key=lambda x: silhouette_scores[x])
            results.append(f"\n🏆 OPTIMAL K-MEANS: k={best_k} (Silhouette={silhouette_scores[best_k]:.4f})")
            
            # DBSCAN
            results.append(f"\n📊 DBSCAN CLUSTERING:")
            eps_values = [0.3, 0.5, 0.7, 1.0]
            best_dbscan = None
            best_dbscan_score = -1
            
            for eps in eps_values:
                dbscan = DBSCAN(eps=eps, min_samples=5)
                cluster_labels = dbscan.fit_predict(X_scaled)
                
                n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
                n_noise = list(cluster_labels).count(-1)
                
                if n_clusters > 1:
                    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
                    if silhouette_avg > best_dbscan_score:
                        best_dbscan_score = silhouette_avg
                        best_dbscan = eps
                    
                    results.append(f"   eps={eps}: Clusters={n_clusters}, Noise={n_noise}, Silhouette={silhouette_avg:.4f}")
                else:
                    results.append(f"   eps={eps}: Clusters={n_clusters}, Noise={n_noise} (insufficient clusters)")
            
            if best_dbscan:
                results.append(f"\n🏆 OPTIMAL DBSCAN: eps={best_dbscan} (Silhouette={best_dbscan_score:.4f})")
            
            # Final clustering with best parameters
            final_kmeans = KMeans(n_clusters=best_k, random_state=random_state, n_init=10)
            final_labels = final_kmeans.fit_predict(X_scaled)
            
            # Cluster characteristics
            results.append(f"\n📈 CLUSTER CHARACTERISTICS (K-Means, k={best_k}):")
            for cluster in range(best_k):
                cluster_mask = final_labels == cluster
                cluster_size = np.sum(cluster_mask)
                cluster_pct = (cluster_size / len(X)) * 100
                
                results.append(f"   Cluster {cluster}: {cluster_size} samples ({cluster_pct:.1f}%)")
                
                # Show top features for this cluster
                cluster_data = X[cluster_mask]
                cluster_means = cluster_data.mean()
                overall_means = X.mean()
                
                # Find features that are most different from overall mean
                diff = (cluster_means - overall_means).abs().sort_values(ascending=False)
                results.append(f"     Distinctive features: {', '.join(diff.head(3).index)}")
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error in clustering analysis: {str(e)}"

    def _dimensionality_reduction_analysis(self, X: pd.DataFrame, random_state: int) -> str:
        """Perform dimensionality reduction analysis"""
        try:
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            results = []
            results.append("📉 DIMENSIONALITY REDUCTION ANALYSIS")
            results.append("=" * 50)
            
            # PCA Analysis
            results.append(f"\n📊 PRINCIPAL COMPONENT ANALYSIS:")
            
            # Determine optimal number of components
            n_components = min(len(X.columns), len(X), 10)
            pca = PCA(n_components=n_components, random_state=random_state)
            X_pca = pca.fit_transform(X_scaled)
            
            # Explained variance
            explained_variance = pca.explained_variance_ratio_
            cumulative_variance = np.cumsum(explained_variance)
            
            results.append(f"   Original features: {len(X.columns)}")
            results.append(f"   Components analyzed: {n_components}")
            
            for i in range(min(5, n_components)):
                results.append(f"   PC{i+1}: {explained_variance[i]:.4f} ({explained_variance[i]*100:.1f}%)")
            
            # Find components needed for 90% variance
            components_90 = np.argmax(cumulative_variance >= 0.9) + 1 if np.any(cumulative_variance >= 0.9) else n_components
            components_95 = np.argmax(cumulative_variance >= 0.95) + 1 if np.any(cumulative_variance >= 0.95) else n_components
            
            results.append(f"\n   Components for 90% variance: {components_90}")
            results.append(f"   Components for 95% variance: {components_95}")
            results.append(f"   Total variance explained by all components: {cumulative_variance[-1]:.4f}")
            
            # Feature importance in first few PCs
            if n_components >= 2:
                results.append(f"\n🎯 FEATURE IMPORTANCE IN PRINCIPAL COMPONENTS:")
                
                for pc in range(min(3, n_components)):
                    component_importance = pd.DataFrame({
                        'feature': X.columns,
                        'importance': np.abs(pca.components_[pc])
                    }).sort_values('importance', ascending=False)
                    
                    results.append(f"   PC{pc+1} top features: {', '.join(component_importance.head(3)['feature'])}")
            
            # t-SNE (if dataset is not too large)
            if len(X) <= 1000:
                results.append(f"\n📊 t-SNE ANALYSIS:")
                try:
                    tsne = TSNE(n_components=2, random_state=random_state, perplexity=min(30, len(X)-1))
                    X_tsne = tsne.fit_transform(X_scaled)
                    results.append(f"   ✓ t-SNE transformation completed successfully")
                    results.append(f"   Embedding shape: {X_tsne.shape}")
                except Exception as e:
                    results.append(f"   ✗ t-SNE failed: {str(e)}")
            else:
                results.append(f"\n📊 t-SNE ANALYSIS: Skipped (dataset too large: {len(X)} samples)")
            
            # Recommendations
            results.append(f"\n💡 RECOMMENDATIONS:")
            if components_90 < len(X.columns) * 0.5:
                results.append(f"   • Consider using {components_90} components for 90% variance retention")
                results.append(f"   • Dimensionality reduction could significantly reduce feature space")
            else:
                results.append(f"   • Dataset has high intrinsic dimensionality")
                results.append(f"   • Consider feature selection instead of dimensionality reduction")
            
            if len(X.columns) > 50:
                results.append(f"   • High-dimensional dataset detected - PCA strongly recommended")
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error in dimensionality reduction analysis: {str(e)}"

    def _run(self, data_variable_name: str, analysis_type: str, target_column: str = None, 
            test_size: float = 0.2, random_state: int = 42) -> str:
        try:
            if data_variable_name not in self._execution_namespace:
                return f"Error: DataFrame '{data_variable_name}' not found"
            
            df = self._execution_namespace[data_variable_name]
            
            if len(df) < 10:
                return "Error: Dataset too small for meaningful ML analysis (minimum 10 samples required)"
            
            # Prepare data
            X, y = self._prepare_data(df, target_column)
            
            results = []
            results.append("🤖 MACHINE LEARNING ANALYSIS")
            results.append("=" * 60)
            results.append(f"Dataset: {data_variable_name}")
            results.append(f"Analysis Type: {analysis_type.upper()}")
            results.append(f"Shape: {df.shape}")
            
            if analysis_type == "regression":
                if target_column is None:
                    return "Error: Target column required for regression analysis"
                if not pd.api.types.is_numeric_dtype(df[target_column]):
                    return "Error: Target column must be numeric for regression analysis"
                
                results.append(f"Target: {target_column}")
                results.append("")
                results.append(self._regression_analysis(X, y, test_size, random_state))
                
            elif analysis_type == "classification":
                if target_column is None:
                    return "Error: Target column required for classification analysis"
                
                results.append(f"Target: {target_column}")
                results.append(f"Classes: {df[target_column].nunique()}")
                results.append("")
                results.append(self._classification_analysis(X, y, test_size, random_state))
                
            elif analysis_type == "clustering":
                results.append("Mode: Unsupervised Learning")
                results.append("")
                results.append(self._clustering_analysis(X, random_state))
                
            elif analysis_type == "dimensionality_reduction":
                results.append("Mode: Unsupervised Learning")
                results.append("")
                results.append(self._dimensionality_reduction_analysis(X, random_state))
                
            else:
                return f"Error: Unknown analysis type '{analysis_type}'. Available: regression, classification, clustering, dimensionality_reduction"
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error in ML analysis: {str(e)}"

class DataQualityAuditor(BaseTool):
    name: str = "DataQualityAuditor"
    description: str = (
        "Comprehensive data quality assessment across multiple dimensions: completeness, "
        "uniqueness, validity, consistency, and accuracy. Provides detailed quality scores "
        "and remediation recommendations."
    )
    args_schema: Type[BaseModel] = DataQualityAuditorSchema
    _execution_namespace: Dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(self, namespace: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if namespace is not None:
            self._execution_namespace = namespace

    def _assess_completeness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data completeness"""
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        completeness_score = ((total_cells - missing_cells) / total_cells) * 100
        
        column_completeness = {}
        for col in df.columns:
            missing_pct = (df[col].isnull().sum() / len(df)) * 100
            column_completeness[col] = 100 - missing_pct
        
        return {
            'overall_score': completeness_score,
            'column_scores': column_completeness,
            'critical_columns': [col for col, score in column_completeness.items() if score < 50],
            'missing_patterns': df.isnull().sum().to_dict()
        }

    def _assess_uniqueness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data uniqueness"""
        duplicate_rows = df.duplicated().sum()
        uniqueness_score = ((len(df) - duplicate_rows) / len(df)) * 100 if len(df) > 0 else 100
        
        column_uniqueness = {}
        for col in df.columns:
            unique_ratio = df[col].nunique() / len(df) if len(df) > 0 else 1
            column_uniqueness[col] = min(unique_ratio * 100, 100)
        
        return {
            'overall_score': uniqueness_score,
            'duplicate_rows': duplicate_rows,
            'column_scores': column_uniqueness,
            'low_diversity_columns': [col for col, score in column_uniqueness.items() if score < 20]
        }

    def _assess_validity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data validity"""
        validity_issues = {}
        validity_scores = {}
        
        for col in df.columns:
            issues = []
            valid_count = len(df)
            
            if pd.api.types.is_numeric_dtype(df[col]):
                # Check for infinite values
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    issues.append(f"{inf_count} infinite values")
                    valid_count -= inf_count
                
                # Check for negative values where they might not make sense
                if 'age' in col.lower() or 'count' in col.lower() or 'quantity' in col.lower():
                    negative_count = (df[col] < 0).sum()
                    if negative_count > 0:
                        issues.append(f"{negative_count} negative values")
                        valid_count -= negative_count
            
            elif pd.api.types.is_object_dtype(df[col]):
                # Check for empty strings
                empty_strings = (df[col] == '').sum()
                if empty_strings > 0:
                    issues.append(f"{empty_strings} empty strings")
                    valid_count -= empty_strings
                
                # Check for email format if column name suggests email
                if 'email' in col.lower():
                    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}
                    invalid_emails = ~df[col].str.match(email_pattern, na=False)
                    invalid_count = invalid_emails.sum()
                    if invalid_count > 0:
                        issues.append(f"{invalid_count} invalid email formats")
                        valid_count -= invalid_count
            
            validity_score = (valid_count / len(df)) * 100 if len(df) > 0 else 100
            validity_scores[col] = validity_score
            if issues:
                validity_issues[col] = issues
        
        overall_validity = np.mean(list(validity_scores.values()))
        
        return {
            'overall_score': overall_validity,
            'column_scores': validity_scores,
            'issues': validity_issues,
            'problematic_columns': [col for col, score in validity_scores.items() if score < 90]
        }

    def _assess_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data consistency"""
        consistency_issues = {}
        consistency_scores = {}
        
        for col in df.columns:
            issues = []
            consistency_score = 100
            
            if pd.api.types.is_object_dtype(df[col]):
                # Check for case inconsistencies
                if df[col].nunique() != df[col].str.lower().nunique():
                    case_issues = df[col].nunique() - df[col].str.lower().nunique()
                    issues.append(f"{case_issues} case inconsistencies")
                    consistency_score -= min(case_issues * 5, 30)
                
                # Check for whitespace inconsistencies
                stripped_unique = df[col].str.strip().nunique()
                if df[col].nunique() != stripped_unique:
                    whitespace_issues = df[col].nunique() - stripped_unique
                    issues.append(f"{whitespace_issues} whitespace inconsistencies")
                    consistency_score -= min(whitespace_issues * 3, 20)
            
            elif pd.api.types.is_numeric_dtype(df[col]):
                # Check for scale inconsistencies (outliers)
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = len(df[(df[col] < Q1 - 3*IQR) | (df[col] > Q3 + 3*IQR)])
                if outliers > len(df) * 0.05:  # More than 5% outliers
                    issues.append(f"{outliers} potential scale inconsistencies")
                    consistency_score -= min(outliers, 30)
            
            consistency_scores[col] = max(consistency_score, 0)
            if issues:
                consistency_issues[col] = issues
        
        overall_consistency = np.mean(list(consistency_scores.values()))
        
        return {
            'overall_score': overall_consistency,
            'column_scores': consistency_scores,
            'issues': consistency_issues,
            'inconsistent_columns': [col for col, score in consistency_scores.items() if score < 80]
        }

    def _assess_accuracy(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data accuracy (statistical indicators)"""
        accuracy_scores = {}
        accuracy_issues = {}
        
        for col in df.columns:
            issues = []
            accuracy_score = 100
            
            if pd.api.types.is_numeric_dtype(df[col]):
                # Check for statistical anomalies
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    mean_val = col_data.mean()
                    std_val = col_data.std()
                    
                    # Check for extreme outliers (beyond 4 standard deviations)
                    extreme_outliers = np.abs((col_data - mean_val) / std_val) > 4
                    extreme_count = extreme_outliers.sum()
                    
                    if extreme_count > 0:
                        issues.append(f"{extreme_count} extreme statistical outliers")
                        accuracy_score -= min(extreme_count * 2, 40)
                    
                    # Check for suspicious repeated values
                    most_common_value = col_data.mode()
                    if len(most_common_value) > 0:
                        most_common_count = (col_data == most_common_value.iloc[0]).sum()
                        if most_common_count > len(col_data) * 0.8:  # More than 80% same value
                            issues.append(f"Suspicious repeated value dominance")
                            accuracy_score -= 30
            
            elif pd.api.types.is_object_dtype(df[col]):
                # Check for suspicious patterns in text data
                unique_ratio = df[col].nunique() / len(df) if len(df) > 0 else 1
                if unique_ratio < 0.01 and df[col].nunique() > 1:  # Very low diversity but not constant
                    issues.append(f"Suspiciously low text diversity")
                    accuracy_score -= 25
            
            accuracy_scores[col] = max(accuracy_score, 0)
            if issues:
                accuracy_issues[col] = issues
        
        overall_accuracy = np.mean(list(accuracy_scores.values()))
        
        return {
            'overall_score': overall_accuracy,
            'column_scores': accuracy_scores,
            'issues': accuracy_issues,
            'questionable_columns': [col for col, score in accuracy_scores.items() if score < 70]
        }

    def _generate_remediation_plan(self, assessments: Dict[str, Dict]) -> List[str]:
        """Generate data remediation recommendations"""
        recommendations = []
        
        # Completeness recommendations
        completeness = assessments['completeness']
        if completeness['overall_score'] < 90:
            recommendations.append("🔧 COMPLETENESS IMPROVEMENTS:")
            if completeness['critical_columns']:
                recommendations.append(f"   • Consider removing columns with <50% data: {completeness['critical_columns']}")
            recommendations.append("   • Implement imputation strategies for missing values")
            recommendations.append("   • Investigate patterns in missing data")
        
        # Uniqueness recommendations
        uniqueness = assessments['uniqueness']
        if uniqueness['duplicate_rows'] > 0:
            recommendations.append("🔧 UNIQUENESS IMPROVEMENTS:")
            recommendations.append(f"   • Remove {uniqueness['duplicate_rows']} duplicate rows")
            
        if uniqueness['low_diversity_columns']:
            recommendations.append(f"   • Investigate low-diversity columns: {uniqueness['low_diversity_columns']}")
        
        # Validity recommendations
        validity = assessments['validity']
        if validity['overall_score'] < 95:
            recommendations.append("🔧 VALIDITY IMPROVEMENTS:")
            for col, issues in validity['issues'].items():
                for issue in issues:
                    recommendations.append(f"   • Fix {col}: {issue}")
        
        # Consistency recommendations
        consistency = assessments['consistency']
        if consistency['overall_score'] < 90:
            recommendations.append("🔧 CONSISTENCY IMPROVEMENTS:")
            for col, issues in consistency['issues'].items():
                for issue in issues:
                    recommendations.append(f"   • Fix {col}: {issue}")
        
        # Accuracy recommendations
        accuracy = assessments['accuracy']
        if accuracy['overall_score'] < 85:
            recommendations.append("🔧 ACCURACY IMPROVEMENTS:")
            for col, issues in accuracy['issues'].items():
                for issue in issues:
                    recommendations.append(f"   • Investigate {col}: {issue}")
        
        # Overall recommendations
        if len(recommendations) == 0:
            recommendations.append("✅ DATA QUALITY: Excellent - No major issues detected")
        else:
            recommendations.insert(0, "📋 PRIORITY ACTIONS:")
        
        return recommendations

    def _run(self, data_variable_name: str, quality_checks: List[str] = None, 
            generate_remediation_plan: bool = True) -> str:
        try:
            if data_variable_name not in self._execution_namespace:
                return f"Error: DataFrame '{data_variable_name}' not found"
            
            df = self._execution_namespace[data_variable_name]
            
            if quality_checks is None:
                quality_checks = ["completeness", "uniqueness", "validity", "consistency", "accuracy"]
            
            report = []
            report.append("🔍 DATA QUALITY AUDIT REPORT")
            report.append("=" * 60)
            report.append(f"Dataset: {data_variable_name}")
            report.append(f"Shape: {df.shape}")
            report.append(f"Audit Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append("")
            
            assessments = {}
            
            # Run quality assessments
            if "completeness" in quality_checks:
                assessments['completeness'] = self._assess_completeness(df)
                
            if "uniqueness" in quality_checks:
                assessments['uniqueness'] = self._assess_uniqueness(df)
                
            if "validity" in quality_checks:
                assessments['validity'] = self._assess_validity(df)
                
            if "consistency" in quality_checks:
                assessments['consistency'] = self._assess_consistency(df)
                
            if "accuracy" in quality_checks:
                assessments['accuracy'] = self._assess_accuracy(df)
            
            # Overall quality score
            overall_scores = [assessment['overall_score'] for assessment in assessments.values()]
            overall_quality = np.mean(overall_scores) if overall_scores else 0
            
            # Quality summary
            report.append("📊 QUALITY SUMMARY")
            report.append("-" * 30)
            report.append(f"Overall Quality Score: {overall_quality:.1f}/100")
            
            quality_grade = "A+" if overall_quality >= 95 else \
                           "A" if overall_quality >= 90 else \
                           "B+" if overall_quality >= 85 else \
                           "B" if overall_quality >= 80 else \
                           "C+" if overall_quality >= 75 else \
                           "C" if overall_quality >= 70 else \
                           "D" if overall_quality >= 60 else "F"
            
            report.append(f"Quality Grade: {quality_grade}")
            report.append("")
            
            # Detailed results for each dimension
            for dimension, assessment in assessments.items():
                report.append(f"📈 {dimension.upper()} ASSESSMENT")
                report.append("-" * 30)
                report.append(f"Overall Score: {assessment['overall_score']:.1f}/100")
                
                if dimension == "completeness":
                    report.append(f"Missing Data: {(100 - assessment['overall_score']):.1f}%")
                    if assessment['critical_columns']:
                        report.append(f"Critical Columns (<50% complete): {assessment['critical_columns']}")
                    
                    worst_columns = sorted(assessment['column_scores'].items(), key=lambda x: x[1])[:3]
                    if worst_columns:
                        report.append("Worst Completeness:")
                        for col, score in worst_columns:
                            report.append(f"   {col}: {score:.1f}%")
                
                elif dimension == "uniqueness":
                    report.append(f"Duplicate Rows: {assessment['duplicate_rows']}")
                    if assessment['low_diversity_columns']:
                        report.append(f"Low Diversity Columns: {assessment['low_diversity_columns']}")
                
                elif dimension == "validity":
                    if assessment['issues']:
                        report.append("Validity Issues:")
                        for col, issues in assessment['issues'].items():
                            report.append(f"   {col}: {', '.join(issues)}")
                
                elif dimension == "consistency":
                    if assessment['issues']:
                        report.append("Consistency Issues:")
                        for col, issues in assessment['issues'].items():
                            report.append(f"   {col}: {', '.join(issues)}")
                
                elif dimension == "accuracy":
                    if assessment['issues']:
                        report.append("Accuracy Concerns:")
                        for col, issues in assessment['issues'].items():
                            report.append(f"   {col}: {', '.join(issues)}")
                
                report.append("")
            
            # Remediation plan
            if generate_remediation_plan:
                recommendations = self._generate_remediation_plan(assessments)
                report.append("💡 REMEDIATION PLAN")
                report.append("=" * 30)
                report.extend(recommendations)
            
            return "\n".join(report)
            
        except Exception as e:
            return f"Error in data quality audit: {str(e)}"

class FeatureEngineeringTool(BaseTool):
    name: str = "FeatureEngineeringTool"
    description: str = (
        "Automated feature engineering including encoding, scaling, interaction features, "
        "polynomial features, binning, and feature selection. Creates ML-ready datasets "
        "with optimized feature sets."
    )
    args_schema: Type[BaseModel] = FeatureEngineeringSchema
    _execution_namespace: Dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(self, namespace: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if namespace is not None:
            self._execution_namespace = namespace

    def _encode_categorical_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Encode categorical features using multiple strategies"""
        df_encoded = df.copy()
        encoding_info = {}
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            
            if unique_count <= 10:  # Low cardinality - use one-hot encoding
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded.drop(columns=[col]), dummies], axis=1)
                encoding_info[col] = {
                    'method': 'one_hot',
                    'new_columns': dummies.columns.tolist(),
                    'original_categories': df[col].unique().tolist()
                }
                
            elif unique_count <= 50:  # Medium cardinality - use label encoding
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df[col].astype(str))
                encoding_info[col] = {
                    'method': 'label_encoding',
                    'encoder': le,
                    'classes': le.classes_.tolist()
                }
                
            else:  # High cardinality - use frequency encoding
                freq_map = df[col].value_counts(normalize=True).to_dict()
                df_encoded[col + '_frequency'] = df[col].map(freq_map)
                df_encoded = df_encoded.drop(columns=[col])
                encoding_info[col] = {
                    'method': 'frequency_encoding',
                    'frequency_map': freq_map,
                    'new_column': col + '_frequency'
                }
        
        return df_encoded, encoding_info

    def _scale_numerical_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Scale numerical features using StandardScaler"""
        df_scaled = df.copy()
        scaling_info = {}
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 0:
            scaler = StandardScaler()
            df_scaled[numerical_cols] = scaler.fit_transform(df[numerical_cols])
            
            scaling_info = {
                'scaler': scaler,
                'scaled_columns': numerical_cols.tolist(),
                'means': scaler.mean_.tolist(),
                'scales': scaler.scale_.tolist()
            }
        
        return df_scaled, scaling_info

    def _create_interaction_features(self, df: pd.DataFrame, max_interactions: int = 10) -> Tuple[pd.DataFrame, List[str]]:
        """Create interaction features between numerical columns"""
        df_interactions = df.copy()
        interaction_cols = []
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numerical_cols) >= 2:
            interactions_created = 0
            
            for i in range(len(numerical_cols)):
                for j in range(i + 1, len(numerical_cols)):
                    if interactions_created >= max_interactions:
                        break
                        
                    col1, col2 = numerical_cols[i], numerical_cols[j]
                    interaction_name = f"{col1}_x_{col2}"
                    
                    df_interactions[interaction_name] = df[col1] * df[col2]
                    interaction_cols.append(interaction_name)
                    interactions_created += 1
                
                if interactions_created >= max_interactions:
                    break
        
        return df_interactions, interaction_cols

    def _create_polynomial_features(self, df: pd.DataFrame, degree: int = 2, max_features: int = 5) -> Tuple[pd.DataFrame, List[str]]:
        """Create polynomial features for numerical columns"""
        from sklearn.preprocessing import PolynomialFeatures
        
        df_poly = df.copy()
        poly_cols = []
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns[:max_features]
        
        if len(numerical_cols) > 0:
            for col in numerical_cols:
                # Create squared terms
                if degree >= 2:
                    df_poly[f"{col}_squared"] = df[col] ** 2
                    poly_cols.append(f"{col}_squared")
                
                # Create cubed terms
                if degree >= 3:
                    df_poly[f"{col}_cubed"] = df[col] ** 3
                    poly_cols.append(f"{col}_cubed")
        
        return df_poly, poly_cols

    def _create_binned_features(self, df: pd.DataFrame, n_bins: int = 5) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Create binned versions of numerical features"""
        df_binned = df.copy()
        binning_info = {}
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if df[col].nunique() > n_bins * 2:  # Only bin if sufficient unique values
                try:
                    df_binned[f"{col}_binned"], bin_edges = pd.cut(df[col], bins=n_bins, retbins=True, labels=False)
                    binning_info[col] = {
                        'bin_edges': bin_edges.tolist(),
                        'new_column': f"{col}_binned"
                    }
                except:
                    pass  # Skip if binning fails
        
        return df_binned, binning_info

    def _select_features(self, df: pd.DataFrame, target_column: str, k: int = 10) -> Tuple[pd.DataFrame, List[str]]:
        """Select top k features using statistical tests"""
        if target_column not in df.columns:
            return df, df.columns.tolist()
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical target
        if not pd.api.types.is_numeric_dtype(y):
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))
        
        # Fill missing values
        X_filled = X.fillna(X.mean() if X.select_dtypes(include=[np.number]).shape[1] > 0 else 0)
        
        try:
            selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
            X_selected = selector.fit_transform(X_filled, y)
            
            selected_features = X.columns[selector.get_support()].tolist()
            df_selected = pd.concat([pd.DataFrame(X_selected, columns=selected_features), y.to_frame(target_column)], axis=1)
            
            return df_selected, selected_features
            
        except:
            # Fallback to all features if selection fails
            return df, X.columns.tolist()

    def _run(self, data_variable_name: str, operations: List[str] = None, target_column: str = None) -> str:
        try:
            if data_variable_name not in self._execution_namespace:
                return f"Error: DataFrame '{data_variable_name}' not found"
            
            df = self._execution_namespace[data_variable_name]
            original_shape = df.shape
            
            if operations is None:
                operations = ["encoding", "scaling", "interaction", "polynomial", "binning"]
            
            report = []
            report.append("🛠️ FEATURE ENGINEERING REPORT")
            report.append("=" * 60)
            report.append(f"Original Dataset: {data_variable_name}")
            report.append(f"Original Shape: {original_shape}")
            report.append(f"Operations: {', '.join(operations)}")
            report.append("")
            
            df_engineered = df.copy()
            engineering_log = {}
            
            # 1. Encoding
            if "encoding" in operations:
                report.append("🔤 CATEGORICAL ENCODING")
                report.append("-" * 30)
                
                categorical_cols = df_engineered.select_dtypes(include=['object']).columns
                if len(categorical_cols) > 0:
                    df_engineered, encoding_info = self._encode_categorical_features(df_engineered)
                    engineering_log['encoding'] = encoding_info
                    
                    for col, info in encoding_info.items():
                        report.append(f"✓ {col}: {info['method']}")
                        if info['method'] == 'one_hot':
                            report.append(f"   Created columns: {info['new_columns']}")
                        elif info['method'] == 'frequency_encoding':
                            report.append(f"   Created column: {info['new_column']}")
                    
                    report.append(f"Shape after encoding: {df_engineered.shape}")
                else:
                    report.append("No categorical columns found")
                report.append("")
            
            # 2. Scaling
            if "scaling" in operations:
                report.append("📏 NUMERICAL SCALING")
                report.append("-" * 30)
                
                numerical_cols = df_engineered.select_dtypes(include=[np.number]).columns
                if len(numerical_cols) > 0:
                    df_engineered, scaling_info = self._scale_numerical_features(df_engineered)
                    engineering_log['scaling'] = scaling_info
                    
                    report.append(f"✓ Scaled {len(scaling_info['scaled_columns'])} numerical columns")
                    report.append(f"   Columns: {scaling_info['scaled_columns']}")
                else:
                    report.append("No numerical columns found")
                report.append("")
            
            # 3. Interaction Features
            if "interaction" in operations:
                report.append("🔗 INTERACTION FEATURES")
                report.append("-" * 30)
                
                df_engineered, interaction_cols = self._create_interaction_features(df_engineered)
                engineering_log['interactions'] = interaction_cols
                
                if interaction_cols:
                    report.append(f"✓ Created {len(interaction_cols)} interaction features")
                    report.append(f"   Features: {interaction_cols[:5]}{'...' if len(interaction_cols) > 5 else ''}")
                else:
                    report.append("No interaction features created")
                report.append("")
            
            # 4. Polynomial Features
            if "polynomial" in operations:
                report.append("📈 POLYNOMIAL FEATURES")
                report.append("-" * 30)
                
                df_engineered, poly_cols = self._create_polynomial_features(df_engineered)
                engineering_log['polynomial'] = poly_cols
                
                if poly_cols:
                    report.append(f"✓ Created {len(poly_cols)} polynomial features")
                    report.append(f"   Features: {poly_cols}")
                else:
                    report.append("No polynomial features created")
                report.append("")
            
            # 5. Binning
            if "binning" in operations:
                report.append("📊 FEATURE BINNING")
                report.append("-" * 30)
                
                df_engineered, binning_info = self._create_binned_features(df_engineered)
                engineering_log['binning'] = binning_info
                
                if binning_info:
                    report.append(f"✓ Created {len(binning_info)} binned features")
                    for col, info in binning_info.items():
                        report.append(f"   {col} → {info['new_column']}")
                else:
                    report.append("No binned features created")
                report.append("")
            
            # 6. Feature Selection (if target provided)
            if target_column and target_column in df_engineered.columns:
                report.append("🎯 FEATURE SELECTION")
                report.append("-" * 30)
                
                df_selected, selected_features = self._select_features(df_engineered, target_column, k=20)
                engineering_log['feature_selection'] = selected_features
                
                report.append(f"✓ Selected {len(selected_features)} most important features")
                report.append(f"   Top features: {selected_features[:10]}")
                
                # Use selected features as final dataset
                df_engineered = df_selected
                report.append("")
            
            # Save engineered dataset
            engineered_name = f"{data_variable_name}_engineered"
            self._execution_namespace[engineered_name] = df_engineered
            
            # Final summary
            final_shape = df_engineered.shape
            report.append("📋 ENGINEERING SUMMARY")
            report.append("-" * 30)
            report.append(f"Original Shape: {original_shape}")
            report.append(f"Final Shape: {final_shape}")
            report.append(f"Features Added: {final_shape[1] - original_shape[1]}")
            report.append(f"✓ Engineered dataset saved as '{engineered_name}'")
            
            # ML Readiness Assessment
            report.append("")
            report.append("🤖 ML READINESS ASSESSMENT")
            report.append("-" * 30)
            
            numeric_features = len(df_engineered.select_dtypes(include=[np.number]).columns)
            categorical_features = len(df_engineered.select_dtypes(include=['object']).columns)
            missing_values = df_engineered.isnull().sum().sum()
            
            report.append(f"Numerical Features: {numeric_features}")
            report.append(f"Categorical Features: {categorical_features}")
            report.append(f"Missing Values: {missing_values}")
            
            readiness_score = 100
            if missing_values > 0:
                readiness_score -= min(missing_values * 2, 30)
            if categorical_features > numeric_features:
                readiness_score -= 10
            
            report.append(f"ML Readiness Score: {readiness_score:.1f}/100")
            
            if readiness_score >= 90:
                report.append("✅ Dataset is ready for machine learning!")
            elif readiness_score >= 70:
                report.append("⚠️ Dataset needs minor adjustments")
            else:
                report.append("❌ Dataset requires significant preprocessing")
            
            return "\n".join(report)
            
        except Exception as e:
            return f"Error in feature engineering: {str(e)}"

# Export all tools for easy importing
__all__ = [
    'AdvancedDataProfiler',
    'AdvancedVisualizationGenerator', 
    'MLAnalysisTool',
    'DataQualityAuditor',
    'FeatureEngineeringTool'
]

# Example usage and tool configuration
def create_advanced_analysis_tools(namespace: Dict[str, Any] = None) -> Dict[str, BaseTool]:
    """
    Factory function to create all advanced data analysis tools with shared namespace.
    
    Args:
        namespace: Shared execution namespace for tools
        
    Returns:
        Dictionary of initialized tools
    """
    tools = {
        'profiler': AdvancedDataProfiler(namespace=namespace),
        'visualizer': AdvancedVisualizationGenerator(namespace=namespace),
        'ml_analyzer': MLAnalysisTool(namespace=namespace),
        'quality_auditor': DataQualityAuditor(namespace=namespace),
        'feature_engineer': FeatureEngineeringTool(namespace=namespace)
    }
    
    return tools

# Tool configuration for CrewAI integration
ADVANCED_TOOL_CONFIG = {
    'tools': [
        AdvancedDataProfiler,
        AdvancedVisualizationGenerator,
        MLAnalysisTool,
        DataQualityAuditor,
        FeatureEngineeringTool
    ],
    'description': "Advanced data analysis toolkit with ML capabilities",
    'version': "2.0.0",
    'dependencies': [
        'pandas>=1.3.0',
        'numpy>=1.21.0',
        'scikit-learn>=1.0.0',
        'matplotlib>=3.4.0',
        'seaborn>=0.11.0',
        'scipy>=1.7.0'
    ]
}