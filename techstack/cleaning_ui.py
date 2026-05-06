# techstack/cleaning_ui.py
import streamlit as st
import pandas as pd
import numpy as np

def display_data_cleaning_utility():
    """
    Displays a UI for cleaning data, modifying the DataFrame in st.session_state directly.
    """
    st.header("🧹 Data Cleaning & Imputation Utility")

    if 'df' not in st.session_state or st.session_state.df.empty:
        st.warning("Please upload data first.")
        return

    # Display a summary of missing data
    missing_data = st.session_state.df.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    
    if not missing_data.empty:
        st.subheader("Missing Data Summary")
        st.dataframe(missing_data.to_frame("Missing Values Count"))
    else:
        st.success("🎉 No missing values detected in the dataset!")
        return

    st.markdown("---")
    st.subheader("Imputation Strategies")
    
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Numeric Columns")
        numeric_cols = st.session_state.df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols:
            num_col_to_impute = st.selectbox("Select a numeric column:", numeric_cols)
            num_strategy = st.radio("Select a strategy:", ["Fill with Mean", "Fill with Median", "Fill with Zero"], key=f"num_{num_col_to_impute}")
            
            if st.button("Apply to Numeric Column", key=f"apply_num_{num_col_to_impute}"):
                if num_strategy == "Fill with Mean":
                    fill_value = st.session_state.df[num_col_to_impute].mean()
                elif num_strategy == "Fill with Median":
                    fill_value = st.session_state.df[num_col_to_impute].median()
                else: # Fill with Zero
                    fill_value = 0
                
                st.session_state.df[num_col_to_impute].fillna(fill_value, inplace=True)
                st.success(f"Filled missing values in '{num_col_to_impute}'. The data for this session is now updated.")
                st.rerun() # Rerun to update the missing data summary
        else:
            st.info("No numeric columns with missing data.")

    with col2:
        st.markdown("#### Categorical Columns")
        categorical_cols = st.session_state.df.select_dtypes(include=['object', 'category']).columns.tolist()
        if categorical_cols:
            cat_col_to_impute = st.selectbox("Select a categorical column:", categorical_cols)
            cat_strategy = st.radio("Select a strategy:", ["Fill with Mode (most frequent)", "Fill with 'Missing'"], key=f"cat_{cat_col_to_impute}")

            if st.button("Apply to Categorical Column", key=f"apply_cat_{cat_col_to_impute}"):
                if cat_strategy == "Fill with Mode (most frequent)":
                    fill_value = st.session_state.df[cat_col_to_impute].mode()[0]
                else: # Fill with 'Missing'
                    fill_value = "Missing"
                
                st.session_state.df[cat_col_to_impute].fillna(fill_value, inplace=True)
                st.success(f"Filled missing values in '{cat_col_to_impute}'. The data for this session is now updated.")
                st.rerun()
        else:
            st.info("No categorical columns with missing data.")