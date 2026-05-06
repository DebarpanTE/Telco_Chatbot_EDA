import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Statistical and ML imports
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import statsmodels.api as sm

class TimeSeriesAnalyzer:
    """Time Series Analysis and Forecasting"""
    def __init__(self, df):
        self.df = df
        self.date_columns = self._identify_date_columns()
        self.numeric_columns = self._identify_numeric_columns()
    
    def _identify_date_columns(self):
        """Identify potential date columns"""
        date_columns = []
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                try:
                    pd.to_datetime(self.df[col].dropna().iloc[:100])
                    date_columns.append(col)
                except:
                    continue
        return date_columns
    
    def _identify_numeric_columns(self):
        """Identify numeric columns suitable for forecasting"""
        return self.df.select_dtypes(include=[np.number]).columns.tolist()
    
    def prepare_time_series_data(self, date_col, value_col):
        """Prepare data for time series analysis"""
        try:
            df_ts = self.df[[date_col, value_col]].copy()
            df_ts = df_ts.dropna()
            if df_ts.empty:
                st.warning("Data is empty after removing rows with missing values.")
                return None
            df_ts[date_col] = pd.to_datetime(df_ts[date_col])
            df_ts = df_ts.sort_values(date_col)
            df_ts.set_index(date_col, inplace=True)
            
            # Handle duplicates by taking mean
            df_ts = df_ts.groupby(df_ts.index).mean()
            df_ts = df_ts.asfreq('D').fillna(0)
            
            return df_ts
        except Exception as e:
            st.error(f"Error preparing time series data: {str(e)}")
            return None
    
    def decompose_time_series(self, date_col, value_col, period=None):
        """Perform time series decomposition"""
        try:
            ts_data = self.prepare_time_series_data(date_col, value_col)
            if ts_data is None or len(ts_data) < 10:
                return None, "Insufficient data for decomposition"
            
            # Auto-detect period if not provided
            if period is None:
                period = min(12, len(ts_data) // 4)
            
            decomposition = seasonal_decompose(ts_data[value_col], 
                                             model='additive', 
                                             period=period)
            
            # Create visualization
            fig = make_subplots(
                rows=4, cols=1,
                subplot_titles=['Original', 'Trend', 'Seasonal', 'Residual'],
                vertical_spacing=0.08
            )
            
            x_data = ts_data.index
            
            fig.add_trace(go.Scatter(x=x_data, y=ts_data[value_col], 
                                   name='Original', line=dict(color='blue')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_data, y=decomposition.trend, 
                                   name='Trend', line=dict(color='red')), row=2, col=1)
            fig.add_trace(go.Scatter(x=x_data, y=decomposition.seasonal, 
                                   name='Seasonal', line=dict(color='green')), row=3, col=1)
            fig.add_trace(go.Scatter(x=x_data, y=decomposition.resid, 
                                   name='Residual', line=dict(color='orange')), row=4, col=1)
            
            fig.update_layout(height=800, title_text=f"Time Series Decomposition: {value_col}")
            fig.update_xaxes(showgrid=True)
            fig.update_yaxes(showgrid=True)
            
            return fig, decomposition
            
        except Exception as e:
            return None, f"Error in decomposition: {str(e)}"
    
    def forecast_arima(self, date_col, value_col, forecast_periods=30):
        """ARIMA forecasting"""
        try:
            ts_data = self.prepare_time_series_data(date_col, value_col)
            if ts_data is None or len(ts_data) < 20:
                return None, "Insufficient data for ARIMA forecasting"
            
            # Fit ARIMA model
            model = ARIMA(ts_data[value_col], order=(1, 1, 1))
            fitted_model = model.fit()
            
            # Generate forecast
            forecast = fitted_model.forecast(steps=forecast_periods)
            forecast_index = pd.date_range(
                start=ts_data.index[-1] + pd.Timedelta(days=1),
                periods=forecast_periods,
                freq='D'
            )
            
            # Create visualization
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data[value_col],
                name='Historical',
                line=dict(color='blue')
            ))
            
            # Forecast
            fig.add_trace(go.Scatter(
                x=forecast_index,
                y=forecast,
                name='Forecast',
                line=dict(color='red', dash='dash')
            ))
            
            fig.update_layout(
                title=f'ARIMA Forecast: {value_col}',
                xaxis_title='Date',
                yaxis_title=value_col,
                hovermode='x unified'
            )
            
            # Model summary
            summary = {
                'AIC': fitted_model.aic,
                'BIC': fitted_model.bic,
                'RMSE': np.sqrt(fitted_model.mse),
                'Forecast_Mean': forecast.mean(),
                'Forecast_Std': forecast.std()
            }
            
            return fig, summary
            
        except Exception as e:
            return None, f"Error in ARIMA forecasting: {str(e)}"
    
    def forecast_exponential_smoothing(self, date_col, value_col, forecast_periods=30):
        """Exponential Smoothing forecasting"""
        try:
            ts_data = self.prepare_time_series_data(date_col, value_col)
            if ts_data is None or len(ts_data) < 20:
                return None, "Insufficient data for Exponential Smoothing"
            
            # Fit Exponential Smoothing model
            model = ExponentialSmoothing(
                ts_data[value_col],
                trend='add',
                seasonal=None if len(ts_data) < 24 else 'add',
                seasonal_periods=12 if len(ts_data) >= 24 else None
            )
            fitted_model = model.fit()
            
            # Generate forecast
            forecast = fitted_model.forecast(forecast_periods)
            forecast_index = pd.date_range(
                start=ts_data.index[-1] + pd.Timedelta(days=1),
                periods=forecast_periods,
                freq='D'
            )
            
            # Create visualization
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data[value_col],
                name='Historical',
                line=dict(color='blue')
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast_index,
                y=forecast,
                name='ETS Forecast',
                line=dict(color='green', dash='dash')
            ))
            
            fig.update_layout(
                title=f'Exponential Smoothing Forecast: {value_col}',
                xaxis_title='Date',
                yaxis_title=value_col
            )
            
            return fig, {'Forecast_Mean': forecast.mean(), 'Forecast_Std': forecast.std()}
            
        except Exception as e:
            return None, f"Error in Exponential Smoothing: {str(e)}"

class FeatureAnalyzer:
    """Feature Analysis with VIF and Mutual Information"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    
    def calculate_vif(self, selected_features: list):
        """Calculate VIF for multicollinearity detection"""
        try:
            if len(selected_features) < 2:
                return None, None, "Error: Please select at least two features."

            # Prepare data by dropping rows with any missing values in the selected columns
            vif_data = self.df[selected_features].dropna()
            if vif_data.empty:
                return None, None, "Error: No data left after removing missing values. The selected columns have no overlapping complete rows."

            vif_df = pd.DataFrame()
            vif_df["Feature"] = vif_data.columns
            vif_df["VIF"] = [
                variance_inflation_factor(vif_data.values, i) for i in range(len(vif_data.columns))
            ]
            vif_df = vif_df.sort_values("VIF", ascending=False)

            # Create plot
            fig = px.bar(vif_df, x="Feature", y="VIF", title="Variance Inflation Factor (VIF) Scores", color="VIF")
            fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
            fig.update_layout(yaxis=dict(title="VIF Score"))
            
            recommendations = {
                "recommended_to_remove": vif_df[vif_df['VIF'] > 10]['Feature'].tolist(),
                "moderate_multicollinearity": vif_df[(vif_df['VIF'] > 5) & (vif_df['VIF'] <= 10)]['Feature'].tolist(),
                "recommended_to_keep": vif_df[vif_df['VIF'] <= 5]['Feature'].tolist()
            }
            return fig, vif_df, recommendations
            
        except Exception as e:
            return None, None, f"Error: An unexpected error occurred - {e}"
    
    def calculate_mutual_information(self, target_column: str, features: list, task_type: str):
        """Calculate Mutual Information (MI) between selected features and a target"""
        try:
            # FIXED: Create dataframe with all required columns
            all_cols = features + [target_column]
            analysis_df = self.df[all_cols].copy()
            
            # FIXED: Handle missing values more intelligently
            # First, check how much data we would lose
            initial_rows = len(analysis_df)
            analysis_df = analysis_df.dropna()
            final_rows = len(analysis_df)
            
            if analysis_df.empty:
                return None, None, "Error: No complete rows found. All rows have at least one missing value in the selected features or target column. Please try:\n1. Using the Data Cleaning tab to impute missing values\n2. Selecting different features with fewer missing values"
            
            # Warn if significant data loss
            if final_rows < initial_rows * 0.5:
                st.warning(f"⚠️ Removed {initial_rows - final_rows} rows ({((initial_rows - final_rows)/initial_rows*100):.1f}%) with missing values. Consider data imputation for better results.")
            
            # Separate features and target
            X = analysis_df[features]
            y = analysis_df[target_column]
            
            # Check if we have enough data
            if len(X) < 10:
                return None, None, f"Error: Only {len(X)} complete rows available after removing missing values. Need at least 10 rows for reliable MI calculation."
            
            # Calculate MI scores based on task type
            if task_type == "regression":
                mi_scores = mutual_info_regression(X, y, random_state=42)
            else:  # classification
                mi_scores = mutual_info_classif(X, y, random_state=42)
            
            # Create results dataframe
            mi_df = pd.DataFrame({
                "Feature": features,
                "MI_Score": mi_scores
            }).sort_values("MI_Score", ascending=False)
            
            # Create visualization
            fig = px.bar(
                mi_df, 
                x="Feature", 
                y="MI_Score", 
                title=f"Mutual Information Scores with Target '{target_column}'",
                color="MI_Score",
                color_continuous_scale="Viridis",
                text="MI_Score"
            )
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig.update_layout(
                yaxis=dict(title="MI Score"),
                xaxis=dict(title="Feature", tickangle=-45),
                showlegend=False
            )
            
            # Generate recommendations
            mean_score = mi_df['MI_Score'].mean()
            std_score = mi_df['MI_Score'].std()
            
            recommendations = {
                "highly_informative": mi_df[mi_df['MI_Score'] > mean_score + std_score]['Feature'].tolist(),
                "moderately_informative": mi_df[(mi_df['MI_Score'] > mean_score) & (mi_df['MI_Score'] <= mean_score + std_score)]['Feature'].tolist(),
                "low_informative": mi_df[mi_df['MI_Score'] <= mean_score]['Feature'].tolist(),
                "data_info": f"Analysis based on {final_rows} complete rows out of {initial_rows} total rows"
            }
            
            return fig, mi_df, recommendations
            
        except Exception as e:
            return None, None, f"Mutual Information calculation failed: {str(e)}"

class MachineLearningAnalyzer:
    """Machine Learning Analysis for Regression and Classification"""
    
    def __init__(self, df):
        self.df = df
        self.numeric_columns = self._get_numeric_columns()
        self.scaler = StandardScaler()
    
    def _get_numeric_columns(self):
        """Get numeric columns"""
        return self.df.select_dtypes(include=[np.number]).columns.tolist()
    
    def prepare_data(self, target_column, feature_columns=None):
        """Prepare data for ML analysis"""
        try:
            if feature_columns is None:
                feature_columns = [col for col in self.numeric_columns if col != target_column]
            
            # Remove target from features if present
            feature_columns = [col for col in feature_columns if col != target_column]
            
            # Combine, drop NaNs, and split back to ensure alignment
            all_cols = feature_columns + [target_column]
            df_clean = self.df[all_cols].dropna()
            
            if df_clean.empty:
                return None, None, "No data available after removing missing values. Please use the Data Cleaning tab to impute missing values first."
            
            X = df_clean[feature_columns]
            y = df_clean[target_column]
            
            # Validation checks
            if not feature_columns:
                return None, None, "No valid feature columns available after processing."
            if y.empty or X.empty:
                return None, None, "No data available after removing missing values."
            if y.dtype == 'object' and len(y.unique()) > 50:
                return None, None, "Target variable has too many unique categories for classification."
            if len(y.unique()) < 2:
                return None, None, "Target variable needs at least two unique values."
            if len(X) < 20:
                return None, None, "Insufficient data after removing missing values. Need at least 20 rows."
            if X.shape[1] < 1:
                return None, None, "No feature columns available for modeling."
            
            return X, y, feature_columns
            
        except Exception as e:
            st.error(f"Error preparing data: {str(e)}")
            return None, None, None
    
    def linear_regression_analysis(self, target_column, feature_columns=None, test_size=0.2):
        """Perform Linear Regression analysis and save the model"""
        try:
            X, y, features = self.prepare_data(target_column, feature_columns)
            if X is None or y is None:
                return None, "Error preparing data for regression"
            
            # Check if it's suitable for regression
            if len(y.unique()) <= 10:
                return None, "Target variable seems categorical. Consider using classification instead."
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            model = LinearRegression()
            model.fit(X_train_scaled, y_train)
            
            # Save the model
            model_path = ""
            try:
                output_dir = "output/models"
                os.makedirs(output_dir, exist_ok=True)
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_filename = f"linear_regression_{timestamp}.joblib"
                model_path = os.path.join(output_dir, model_filename)

                joblib.dump({'model': model, 'scaler': self.scaler}, model_path)
            except Exception as e:
                st.warning(f"Could not save the model: {e}")
            
            # Make predictions
            y_train_pred = model.predict(X_train_scaled)
            y_test_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'Feature': features,
                'Coefficient': model.coef_,
                'Abs_Coefficient': np.abs(model.coef_)
            }).sort_values('Abs_Coefficient', ascending=False)
            
            # Create visualizations
            results = self._create_regression_visualizations(
                y_train, y_train_pred, y_test, y_test_pred, 
                feature_importance, target_column
            )
            
            # Compile results
            analysis_results = {
                'model': model,
                'scaler': self.scaler,
                'metrics': {
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'train_rmse': train_rmse,
                    'test_rmse': test_rmse,
                    'intercept': model.intercept_
                },
                'feature_importance': feature_importance,
                'visualizations': results,
                'recommendations': self._generate_regression_recommendations(
                    train_r2, test_r2, feature_importance
                ),
                'model_path': model_path
            }
            
            return analysis_results, None
            
        except Exception as e:
            return None, f"Error in linear regression analysis: {str(e)}"
    
    def logistic_regression_analysis(self, target_column, feature_columns=None, test_size=0.2):
        """Perform Logistic Regression analysis"""
        try:
            X, y, features = self.prepare_data(target_column, feature_columns)
            if X is None or y is None:
                return None, "Error preparing data for classification"
            
            # Check if suitable for classification
            if len(y.unique()) > 20:
                return None, "Target variable has too many unique values. Consider using regression instead."
            
            # Encode target if categorical
            le = LabelEncoder()
            if y.dtype == 'object':
                y_encoded = le.fit_transform(y.astype(str))
                class_names = le.classes_
            else:
                y_encoded = y
                class_names = sorted(y.unique())
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            model = LogisticRegression(random_state=42, max_iter=1000)
            model.fit(X_train_scaled, y_train)

            # Save the model
            model_path = ""
            try:
                output_dir = "output/models"
                os.makedirs(output_dir, exist_ok=True)
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_filename = f"logistic_regression_{timestamp}.joblib"
                model_path = os.path.join(output_dir, model_filename)

                joblib.dump({'model': model, 'scaler': self.scaler, 'label_encoder': le if y.dtype == 'object' else None}, model_path)
            except Exception as e:
                st.warning(f"Could not save the model: {e}")
            
            # Make predictions
            y_train_pred = model.predict(X_train_scaled)
            y_test_pred = model.predict(X_test_scaled)
            y_test_proba = model.predict_proba(X_test_scaled)
            
            # Calculate metrics
            train_accuracy = accuracy_score(y_train, y_train_pred)
            test_accuracy = accuracy_score(y_test, y_test_pred)
            
            # Feature importance
            if len(model.coef_) == 1:
                coefficients = model.coef_[0]
            else:
                coefficients = np.mean(np.abs(model.coef_), axis=0)
            
            feature_importance = pd.DataFrame({
                'Feature': features,
                'Importance': np.abs(coefficients)
            }).sort_values('Importance', ascending=False)
            
            # Create visualizations
            results = self._create_classification_visualizations(
                y_test, y_test_pred, y_test_proba, 
                feature_importance, class_names, target_column
            )
            
            # Compile results
            analysis_results = {
                'model': model,
                'scaler': self.scaler,
                'label_encoder': le if y.dtype == 'object' else None,
                'metrics': {
                    'train_accuracy': train_accuracy,
                    'test_accuracy': test_accuracy,
                    'classification_report': classification_report(y_test, y_test_pred, 
                                                                 target_names=[str(c) for c in class_names],
                                                                 output_dict=True)
                },
                'feature_importance': feature_importance,
                'visualizations': results,
                'recommendations': self._generate_classification_recommendations(
                    train_accuracy, test_accuracy, feature_importance
                ),
                'model_path': model_path
            }
            
            return analysis_results, None
            
        except Exception as e:
            return None, f"Error in logistic regression analysis: {str(e)}"
    
    def _create_regression_visualizations(self, y_train, y_train_pred, y_test, y_test_pred, 
                                        feature_importance, target_column):
        """Create visualizations for regression analysis"""
        visualizations = {}
        
        # Actual vs Predicted scatter plot
        fig1 = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Training Set', 'Test Set']
        )
        
        fig1.add_trace(
            go.Scatter(x=y_train, y=y_train_pred, mode='markers', 
                      name='Train', marker=dict(color='blue')),
            row=1, col=1
        )
        
        fig1.add_trace(
            go.Scatter(x=y_test, y=y_test_pred, mode='markers', 
                      name='Test', marker=dict(color='red')),
            row=1, col=2
        )
        
        # Add diagonal line
        min_val = min(min(y_train), min(y_test))
        max_val = max(max(y_train), max(y_test))
        
        fig1.add_trace(
            go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                      mode='lines', name='Perfect Prediction', 
                      line=dict(dash='dash', color='green')),
            row=1, col=1
        )
        
        fig1.add_trace(
            go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                      mode='lines', name='Perfect Prediction', 
                      line=dict(dash='dash', color='green'), showlegend=False),
            row=1, col=2
        )
        
        fig1.update_layout(title=f'Actual vs Predicted: {target_column}')
        fig1.update_xaxes(title_text="Actual")
        fig1.update_yaxes(title_text="Predicted")
        
        visualizations['actual_vs_predicted'] = fig1
        
        # Feature importance
        fig2 = px.bar(
            feature_importance.head(10),
            x='Abs_Coefficient',
            y='Feature',
            orientation='h',
            title='Top 10 Feature Importance (Linear Regression)',
            color='Abs_Coefficient',
            color_continuous_scale='Blues'
        )
        fig2.update_layout(height=400)
        visualizations['feature_importance'] = fig2
        
        return visualizations
    
    def _create_classification_visualizations(self, y_test, y_test_pred, y_test_proba, 
                                            feature_importance, class_names, target_column):
        """Create visualizations for classification analysis"""
        visualizations = {}
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_test_pred)
        
        fig1 = go.Figure(data=go.Heatmap(
            z=cm,
            x=[f'Predicted {c}' for c in class_names],
            y=[f'Actual {c}' for c in class_names],
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 12}
        ))
        
        fig1.update_layout(
            title=f'Confusion Matrix: {target_column}',
            xaxis_title='Predicted',
            yaxis_title='Actual'
        )
        
        visualizations['confusion_matrix'] = fig1
        
        # Feature importance
        fig2 = px.bar(
            feature_importance.head(10),
            x='Importance',
            y='Feature',
            orientation='h',
            title='Top 10 Feature Importance (Logistic Regression)',
            color='Importance',
            color_continuous_scale='Reds'
        )
        fig2.update_layout(height=400)
        visualizations['feature_importance'] = fig2
        
        return visualizations
    
    def _generate_regression_recommendations(self, train_r2, test_r2, feature_importance):
        """Generate recommendations for regression analysis"""
        recommendations = []
        
        if test_r2 > 0.8:
            recommendations.append("🟢 Excellent model performance (R² > 0.8)")
        elif test_r2 > 0.6:
            recommendations.append("🟡 Good model performance (R² > 0.6)")
        else:
            recommendations.append("🔴 Poor model performance (R² < 0.6) - Consider feature engineering")
        
        if train_r2 - test_r2 > 0.1:
            recommendations.append("⚠️ Possible overfitting detected - Consider regularization")
        
        top_features = feature_importance.head(5)['Feature'].tolist()
        recommendations.append(f"📊 Top influential features: {', '.join(top_features)}")
        
        low_importance_features = feature_importance.tail(3)['Feature'].tolist()
        recommendations.append(f"🗑️ Consider removing low-impact features: {', '.join(low_importance_features)}")
        return recommendations
    
    def _generate_classification_recommendations(self, train_accuracy, test_accuracy, feature_importance):
        """Generate recommendations for classification analysis"""
        recommendations = []
        
        if test_accuracy > 0.9:
            recommendations.append("🟢 Excellent model performance (Accuracy > 90%)")
        elif test_accuracy > 0.8:
            recommendations.append("🟡 Good model performance (Accuracy > 80%)")
        else:
            recommendations.append("🔴 Poor model performance (Accuracy < 80%) - Consider feature engineering")
        
        if train_accuracy - test_accuracy > 0.1:
            recommendations.append("⚠️ Possible overfitting detected - Consider regularization")
        
        top_features = feature_importance.head(5)['Feature'].tolist()
        recommendations.append(f"📊 Top influential features: {', '.join(top_features)}")
        
        low_importance_features = feature_importance.tail(3)['Feature'].tolist()
        recommendations.append(f"🗑️ Consider removing low-impact features: {', '.join(low_importance_features)}")
        return recommendations