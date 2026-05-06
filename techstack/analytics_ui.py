import streamlit as st
import pandas as pd
import numpy as np
from advanced_analytics import MachineLearningAnalyzer,TimeSeriesAnalyzer,FeatureAnalyzer
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional,List,Any

def display_time_series_analytics(df):
    """Display Time Series Analytics Interface"""
    st.header("🕒 Time Series Forecasting")
    
    # Initialize analyzer
    ts_analyzer = TimeSeriesAnalyzer(df)
    
    if not ts_analyzer.date_columns:
        st.warning("⚠️ No date columns detected in the dataset. Please ensure you have date columns for time series analysis.")
        return
    
    if not ts_analyzer.numeric_columns:
        st.warning("⚠️ No numeric columns detected for forecasting.")
        return
    
    # Column selection
    col1, col2 = st.columns(2)
    
    with col1:
        date_column = st.selectbox(
            "📅 Select Date Column:",
            ts_analyzer.date_columns,
            help="Choose the column containing dates/timestamps"
        )
    
    with col2:
        value_column = st.selectbox(
            "📊 Select Value Column to Forecast:",
            ts_analyzer.numeric_columns,
            help="Choose the numeric column you want to forecast"
        )
    
    if date_column and value_column:
        # Analysis type selection
        analysis_type = st.selectbox(
            "🔍 Select Analysis Type:",
            ["Time Series Decomposition", "ARIMA Forecasting", "Exponential Smoothing", "All Methods"]
        )
        
        # Forecast parameters
        if analysis_type in ["ARIMA Forecasting", "Exponential Smoothing", "All Methods"]:
            forecast_periods = st.slider(
                "📈 Forecast Periods:",
                min_value=7, max_value=365, value=30,
                help="Number of periods to forecast into the future"
            )
        
        if st.button("🚀 Run Time Series Analysis"):
            with st.spinner("Performing time series analysis..."):
                
                # Decomposition
                if analysis_type in ["Time Series Decomposition", "All Methods"]:
                    st.subheader("📊 Time Series Decomposition")
                    decomp_fig, decomp_result = ts_analyzer.decompose_time_series(date_column, value_column)
                    
                    if decomp_fig:
                        st.plotly_chart(decomp_fig, use_container_width=True)
                        if hasattr(decomp_result, 'trend'):
                            with st.expander("📋 Decomposition Summary"):
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Trend Strength", f"{abs(decomp_result.trend.dropna().std()):.2f}")
                                with col2:
                                    st.metric("Seasonal Strength", f"{abs(decomp_result.seasonal.dropna().std()):.2f}")
                                with col3:
                                    st.metric("Residual Std", f"{decomp_result.resid.dropna().std():.2f}")
                    else:
                        st.error(f"❌ {decomp_result}")
                
                # ARIMA Forecasting
                if analysis_type in ["ARIMA Forecasting", "All Methods"]:
                    st.subheader("📈 ARIMA Forecasting")
                    arima_fig, arima_summary = ts_analyzer.forecast_arima(date_column, value_column, forecast_periods)
                    
                    if arima_fig and isinstance(arima_summary, dict):
                        st.plotly_chart(arima_fig, use_container_width=True)
                        with st.expander("📊 ARIMA Model Summary"):
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("AIC", f"{arima_summary.get('AIC', 0):.2f}")
                            with col2:
                                st.metric("RMSE", f"{arima_summary.get('RMSE',0):.2f}")
                            with col3:
                                st.metric("Forecast Mean", f"{arima_summary.get('Forecast_Mean',0):.2f}")
                    else:
                        st.error(f"❌ {arima_summary}")
                
                # Exponential Smoothing
                if analysis_type in ["Exponential Smoothing", "All Methods"]:
                    st.subheader("📊 Exponential Smoothing Forecasting")
                    ets_fig, ets_summary = ts_analyzer.forecast_exponential_smoothing(date_column, value_column, forecast_periods)
                    
                    if ets_fig and isinstance(ets_summary, dict):
                        st.plotly_chart(ets_fig, use_container_width=True)
                        with st.expander("📊 ETS Model Summary"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Forecast Mean", f"{ets_summary.get('Forecast_Mean', 0):.2f}")
                            with col2:
                                st.metric("Forecast Std", f"{ets_summary.get('Forecast_Std', 0):.2f}")
                    else:
                        st.error(f"❌ {ets_summary}")

def display_feature_analysis(df: pd.DataFrame):
    import streamlit as st
    from techstack.advanced_analytics import FeatureAnalyzer

    st.subheader("🔍 Feature Analysis")

    feature_analyzer = FeatureAnalyzer(df)

    # ---------------- VIF Section ----------------
    selected_features = st.multiselect(
        "Select features for VIF calculation:",
        feature_analyzer.numeric_columns,
        default=feature_analyzer.numeric_columns[:3] if len(feature_analyzer.numeric_columns) >= 3 else feature_analyzer.numeric_columns
    )
    if st.button("🚀 Calculate VIF", key="calculate_vif_btn"):
        if len(selected_features) < 2:
            st.warning("Please select at least two features.")
        else:
            with st.spinner("Calculating VIF..."):
                fig, vif_data, recommendations = feature_analyzer.calculate_vif(selected_features)

            # --- CORRECTED INDENTATION ---
            # This block is now correctly indented to run only after the button is clicked.
            if fig is not None and isinstance(vif_data, pd.DataFrame) and isinstance(recommendations, dict):
                st.success("✅ VIF calculation complete!")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(vif_data)

                with st.expander("📌 VIF Recommendations"):
                    to_remove = recommendations.get("recommended_to_remove", [])
                    st.write("**Remove (VIF > 10):**", to_remove)
            else:
                # Display the error message returned from the backend
                st.error(recommendations if isinstance(recommendations, str) else "⚠️ VIF calculation failed.")


    # ---------------- Mutual Information Section ----------------
    st.markdown("---")
    st.subheader("📊 Mutual Information Analysis")
    target_col = st.selectbox("Select target column:", df.columns)
    mi_features = [col for col in df.columns if col != target_col]
    task_type = st.radio("Task type:", ["classification", "regression"], horizontal=True)

    if st.button("📈 Calculate Mutual Information", key="calculate_mi_btn"):
        if not mi_features:
            st.warning("No features available to analyze.")
        else:
            with st.spinner("Calculating Mutual Information..."):
                fig, mi_data, recommendations = feature_analyzer.calculate_mutual_information(
                    target_col, mi_features, task_type
                )
            
            # CORRECTED INDENTATION: This block now runs only on button click.
            if fig is not None and isinstance(mi_data, pd.DataFrame) and isinstance(recommendations, dict):
                st.success("✅ MI calculation complete!")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(mi_data)
                with st.expander("📌 MI Recommendations"):
                    high_info = recommendations.get("highly_informative", [])
                    st.write("**Highly Informative (>0.05):**", high_info)
            else:
                st.error(recommendations if isinstance(recommendations, str) else "⚠️ MI calculation failed.")

def display_machine_learning_analysis(df):
    """Display Machine Learning Analysis Interface"""
    st.header("🤖 Machine Learning Analysis")
    
    # Initialize analyzer
    ml_analyzer = MachineLearningAnalyzer(df)
    
    if len(ml_analyzer.numeric_columns) < 2:
        st.warning("⚠️ Need at least 2 numeric columns for ML analysis.")
        return
    
    # Analysis type selection
    ml_tabs = st.tabs(["📈 Linear Regression", "🎯 Logistic Regression", "📊 Model Comparison"])
    
    with ml_tabs[0]:
        st.subheader("📈 Linear Regression Analysis")
        st.info("Best for predicting continuous numeric values.")
        
        # Target selection
        target_column = st.selectbox(
            "🎯 Select Target Variable (Continuous):",
            ml_analyzer.numeric_columns,
            key="regression_target",
            help="Choose a continuous numeric variable to predict"
        )
        
        # Feature selection
        available_features = [col for col in ml_analyzer.numeric_columns if col != target_column]
        selected_features = st.multiselect(
            "📊 Select Features:",
            available_features,
            default=available_features[:10],
            help="Choose features to use for prediction"
        )
        
        # Model parameters
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Size:", 0.1, 0.5, 0.2, 0.05)
        with col2:
            random_state = st.number_input("Random State:", value=42, min_value=1)
        
        if selected_features and st.button("🚀 Train Linear Regression"):
            with st.spinner("Training linear regression model..."):
                results, error = ml_analyzer.linear_regression_analysis(
                    target_column, selected_features, test_size
                )
                
                if results:
                    # Display metrics
                    st.subheader("📊 Model Performance")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Train R²", f"{results['metrics']['train_r2']:.3f}")
                    with col2:
                        st.metric("Test R²", f"{results['metrics']['test_r2']:.3f}")
                    with col3:
                        st.metric("Train RMSE", f"{results['metrics']['train_rmse']:.3f}")
                    with col4:
                        st.metric("Test RMSE", f"{results['metrics']['test_rmse']:.3f}")
                    
                    # Display visualizations
                    for viz_name, viz_fig in results['visualizations'].items():
                        st.plotly_chart(viz_fig, use_container_width=True)
                    
                    # Feature importance
                    st.subheader("📋 Feature Importance")
                    st.dataframe(results['feature_importance'], use_container_width=True)
                    
                    # Recommendations
                    st.subheader("💡 Recommendations")
                    for rec in results['recommendations']:
                        if rec.startswith('🟢'):
                            st.success(rec)
                        elif rec.startswith('🟡'):
                            st.warning(rec)
                        elif rec.startswith('🔴'):
                            st.error(rec)
                        else:
                            st.info(rec)
                else:
                    st.error(f"❌ {error}")
    
    with ml_tabs[1]:
        st.subheader("🎯 Logistic Regression Analysis")
        st.info("Best for predicting categories or classes.")
        
        # Target selection (include non-numeric for classification)
        target_column = st.selectbox(
            "🎯 Select Target Variable (Categorical):",
            df.columns,
            key="classification_target",
            help="Choose a categorical variable to predict"
        )
        
        # Show target distribution
        if target_column:
            target_dist = df[target_column].value_counts()
            if len(target_dist) <= 20:
                st.write(f"**Target Distribution:** {dict(target_dist)}")
            else:
                st.warning(f"Target has {len(target_dist)} unique values. Consider using regression instead.")
        
        # Feature selection
        available_features = [col for col in ml_analyzer.numeric_columns if col != target_column]
        selected_features = st.multiselect(
            "📊 Select Features:",
            available_features,
            default=available_features[:10],
            key="classification_features",
            help="Choose numeric features for classification"
        )
        
        # Model parameters
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Size:", 0.1, 0.5, 0.2, 0.05, key="class_test_size")
        with col2:
            random_state = st.number_input("Random State:", value=42, min_value=1, key="class_random_state")
        
        if selected_features and st.button("🚀 Train Logistic Regression"):
            with st.spinner("Training logistic regression model..."):
                results, error = ml_analyzer.logistic_regression_analysis(
                    target_column, selected_features, test_size
                )
                
                if results:
                    # Display metrics
                    st.subheader("📊 Model Performance")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Train Accuracy", f"{results['metrics']['train_accuracy']:.3f}")
                    with col2:
                        st.metric("Test Accuracy", f"{results['metrics']['test_accuracy']:.3f}")
                    
                    # Display visualizations
                    for viz_name, viz_fig in results['visualizations'].items():
                        st.plotly_chart(viz_fig, use_container_width=True)
                    
                    # Classification report
                    st.subheader("📋 Detailed Classification Report")
                    class_report_df = pd.DataFrame(results['metrics']['classification_report']).T
                    st.dataframe(class_report_df, use_container_width=True)
                    
                    # Feature importance
                    st.subheader("📊 Feature Importance")
                    st.dataframe(results['feature_importance'], use_container_width=True)
                    
                    # Recommendations
                    st.subheader("💡 Recommendations")
                    for rec in results['recommendations']:
                        if rec.startswith('🟢'):
                            st.success(rec)
                        elif rec.startswith('🟡'):
                            st.warning(rec)
                        elif rec.startswith('🔴'):
                            st.error(rec)
                        else:
                            st.info(rec)
                else:
                    st.error(f"❌ {error}")
    
    with ml_tabs[2]:
        st.subheader("📊 Model Comparison & Selection Guide")
        st.info("Compare different approaches and get recommendations for your data.")
        
        # Quick data analysis
        numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
        categorical_cols = len(df.select_dtypes(include=['object']).columns)
        total_rows = len(df)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Numeric Columns", numeric_cols)
        with col2:
            st.metric("Categorical Columns", categorical_cols)
        with col3:
            st.metric("Total Rows", total_rows)
        
        # Data suitability analysis
        st.subheader("🎯 Recommended Analysis Types")
        
        recommendations = []
        
        # Time series check
        date_cols = []
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    pd.to_datetime(df[col].dropna().iloc[:100])
                    date_cols.append(col)
                except:
                    continue
        
        if date_cols and numeric_cols > 0:
            recommendations.append("🕒 **Time Series Analysis** - Date columns detected")
        
        # Feature analysis check
        if numeric_cols >= 2:
            recommendations.append("🔍 **Feature Analysis** - Multiple numeric features available")
        
        # ML suitability
        if numeric_cols >= 3:
            recommendations.append("📈 **Linear Regression** - Good for continuous target prediction")
        
        if total_rows > 100:
            recommendations.append("🎯 **Logistic Regression** - Suitable dataset size for classification")
        
        # Display recommendations
        for rec in recommendations:
            st.success(rec)
        
        # Sample size recommendations
        st.subheader("📊 Dataset Suitability")
        
        if total_rows < 50:
            st.error("⚠️ Small dataset (<50 rows) - Results may not be reliable")
        elif total_rows < 200:
            st.warning("⚠️ Moderate dataset (50-200 rows) - Consider simple models")
        else:
            st.success("✅ Good dataset size for machine learning")
        
        # Missing data analysis
        missing_data = df.isnull().sum()
        if missing_data.sum() > 0:
            st.subheader("🔍 Missing Data Analysis")
            missing_df = pd.DataFrame({
                'Column': missing_data.index,
                'Missing Count': missing_data.values,
                'Missing Percentage': (missing_data.values / len(df)) * 100
            })
            missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Percentage', ascending=False)
            
            if len(missing_df) > 0:
                st.dataframe(missing_df, use_container_width=True)
                
                high_missing = missing_df[missing_df['Missing Percentage'] > 50]
                if len(high_missing) > 0:
                    st.error(f"⚠️ Consider removing columns with >50% missing data: {list(high_missing['Column'])}")

def create_analytics_sidebar():
    """Create sidebar for advanced analytics"""
    with st.sidebar:
        st.markdown("### 🔬 Advanced Analytics")
        
        analytics_mode = st.selectbox(
            "Choose Analysis Type:",
            [
                "🕒 Time Series Forecasting",
                "🔍 Feature Analysis",
                "🤖 Machine Learning",
                "📊 All Analytics"
            ]
        )
        
        # Quick tips
        with st.expander("💡 Quick Tips"):
            st.markdown("""
            **Time Series:**
            - Requires date + numeric columns
            - Best for trend analysis & forecasting
            
            **Feature Analysis:**
            - VIF: Detects multicollinearity
            - MI: Measures feature importance
            
            **Machine Learning:**
            - Linear Reg: Continuous targets
            - Logistic Reg: Categorical targets
            """)
        
        return analytics_mode