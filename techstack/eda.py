# techstack/eda.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import altair as alt
import re
from typing import Optional, List

# --- LLM Interaction Helpers ---

def extract_code_blocks(text: str) -> List[str]:
    """Extract Python code blocks from markdown-style text."""
    patterns = [r'```python\s*\n(.*?)\n```', r'```\s*\n(.*?)\n```']
    code_blocks = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        code_blocks.extend(matches)
    return code_blocks

def execute_visualization_code(code: str, df: pd.DataFrame):
    """Safely execute visualization code and display the result after a safety check."""
    # --- NEW: Pre-flight Safety Check ---
    blacklist = [
        "os.", "sys.", "shutil.", "subprocess.", "eval(", "exec(", 
        "open(", "write(", "remove(", "delete(", "rmdir("
    ]
    
    for keyword in blacklist:
        if keyword in code:
            st.error(f"⚠️ **Safety Warning:** The generated code contains a potentially dangerous command (`{keyword}`) and was blocked from running.")
            return # Stop execution
    # --- End of Safety Check ---
    try:
        code_lines = code.strip().split('\n')
        cleaned_code_lines = [line for line in code_lines if not line.strip().startswith('import ')]
        cleaned_code = '\n'.join(cleaned_code_lines)
        
        safe_globals = {
            'df': df, 'pd': pd, 'np': np, 'plt': plt, 'sns': sns, 'px': px, 'go': go, 'alt': alt, 'st': st, 'math': __import__('math'),
            '__builtins__': {'len': len, 'str': str, 'int': int, 'float': float, 'list': list, 'dict': dict, 'range': range, 'enumerate': enumerate, 'zip': zip, 'max': max, 'min': min, 'sum': sum, 'abs': abs, 'round': round, 'sorted': sorted, 'print': print, 'Exception': Exception}
        }
        safe_locals = {}
        exec(cleaned_code, safe_globals, safe_locals)
        
        if 'fig' in safe_locals:
            st.plotly_chart(safe_locals['fig'], use_container_width=True)
        elif 'chart' in safe_locals:
            st.altair_chart(safe_locals['chart'], use_container_width=True)
        elif plt.get_fignums():
            st.pyplot(plt.gcf())
        plt.clf()
    except Exception as e:
        st.error(f"Error executing visualization code: {str(e)}")
        st.code(code, language="python")

def check_for_visualization_request(question: str) -> bool:
    """Check if the user is asking for visualization keywords."""
    viz_keywords = ['plot', 'chart', 'graph', 'visualize', 'histogram', 'scatter', 'bar', 'line', 'pie', 'heatmap', 'boxplot']
    return any(keyword in question.lower() for keyword in viz_keywords)

# --- Automated EDA Functions ---

def show_basic_eda(df: pd.DataFrame):
    """Displays basic EDA information from a DataFrame with quick summaries."""
    st.write("#### 📄 Data Overview")
    
    # --- NEW: Quick Summary Metrics ---
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Columns", f"{df.shape[1]:,}")
    with col3:
        st.metric("Missing Cells", f"{df.isnull().sum().sum():,}")
    with col4:
        mem_usage_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        st.metric("Memory Usage", f"{mem_usage_mb:.2f} MB")
    
    st.markdown("---")
    
    # Existing components
    st.write("#### 📊 Data Preview")
    st.dataframe(df.head(10))
    st.write("#### 📝 Summary Statistics")
    st.dataframe(df.describe(include="all").T)

# techstack/eda.py
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt


def show_advanced_eda(df: pd.DataFrame):
    """Displays advanced EDA plots and tables with multivariate analysis."""
    
    st.write("#### 🔬 Advanced EDA Report")
    
    df_eda = df.copy()
    
    # --- Improved Data Type Detection ---
    numeric_cols = []
    categorical_cols = []
    
    for col in df_eda.columns:
        # Skip datetime columns
        if pd.api.types.is_datetime64_any_dtype(df_eda[col]):
            continue
            
        # Try to convert to numeric and check if it's truly numeric
        if pd.api.types.is_numeric_dtype(df_eda[col]):
            # Already numeric
            numeric_cols.append(col)
        else:
            try:
            # Try converting to numeric
                temp_series = pd.to_numeric(df_eda[col], errors='coerce')
                if (temp_series.notna().sum() / len(df_eda[col].dropna())) > 0.5:
                    df_eda[col] = temp_series
                    numeric_cols.append(col)
                else:
                    categorical_cols.append(col)
            except (ValueError, TypeError):
                categorical_cols.append(col)
    
    # Clean missing value representations
    df_eda.replace(['N/A', 'NA', 'missing', '', 'null', 'NULL'], np.nan, inplace=True)
    
    # Final validation - remove columns that became completely null after conversion
    numeric_cols = [col for col in numeric_cols if df_eda[col].notna().sum() > 0]
    categorical_cols = [col for col in categorical_cols if df_eda[col].notna().sum() > 0]
    
    st.info(f"📊 Detected {len(numeric_cols)} numeric columns and {len(categorical_cols)} categorical columns")
    
   # Create tabs for different analysis types
    tab_list = [
        "Distributions", "Correlations", "Value Counts", 
        "Missing Data", "Multivariate Analysis", "Outlier Detection" #<-- NEW TAB
    ]
    tabs = st.tabs(tab_list)

    with tabs[0]: # Univariate Distributions
        st.markdown("##### 📈 Univariate Distributions")
        
        if categorical_cols:
            cat_col = st.selectbox("Select categorical column:", categorical_cols, key="adv_eda_cat_dist")
            if cat_col:
                value_counts = df_eda[cat_col].value_counts().head(20)  # Limit to top 20 for readability
                fig = px.bar(
                    x=value_counts.index, 
                    y=value_counts.values, 
                    title=f'Distribution of {cat_col} (Top 20 values)',
                    labels={'x': cat_col, 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No categorical columns available for distribution analysis.")
            
        if numeric_cols:
            num_col = st.selectbox("Select numeric column:", numeric_cols, key="adv_eda_num_dist")
            if num_col:
                fig = px.histogram(
                    df_eda, 
                    x=num_col, 
                    title=f'Distribution of {num_col}',
                    marginal="box"  # Add box plot on top
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show basic statistics
                st.write(f"**Statistics for {num_col}:**")
                stats = df_eda[num_col].describe()
                st.dataframe(stats.to_frame("Value"))
        else:
            st.info("No numeric columns available for distribution analysis.")

    with tabs[1]: # Correlations
        st.markdown("##### 🔗 Correlation Analysis")
        if len(numeric_cols) > 1:
            # Allow user to select which numeric columns to include in correlation
            selected_corr_cols = st.multiselect(
                "Select numeric columns for correlation analysis:",
                options=numeric_cols,
                default=numeric_cols[:min(len(numeric_cols), 10)]  # Default to first 10
            )
            
            if len(selected_corr_cols) > 1:
                corr = df_eda[selected_corr_cols].corr()
                fig = px.imshow(
                    corr, 
                    text_auto=True, 
                    title="Correlation Matrix Heatmap",
                    color_continuous_scale="RdBu_r",
                    aspect="auto"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show strongest correlations
                st.write("**Strongest Correlations:**")
                corr_pairs = []
                for i in range(len(corr.columns)):
                    for j in range(i+1, len(corr.columns)):
                        corr_pairs.append({
                            'Column 1': corr.columns[i],
                            'Column 2': corr.columns[j],
                            'Correlation': corr.iloc[i, j]
                        })
                
                corr_df = pd.DataFrame(corr_pairs)
                corr_df = corr_df.reindex(corr_df['Correlation'].abs().sort_values(ascending=False).index)
                st.dataframe(corr_df.head(10))
            else:
                st.warning("Please select at least 2 numeric columns for correlation analysis.")
        else:
            st.info("Correlation analysis requires at least two numeric columns.")

    with tabs[2]: # Value Counts
        st.markdown("##### #️⃣ Value Counts")
        if categorical_cols:
            cat_col_val = st.selectbox("Select categorical column:", categorical_cols, key="adv_eda_val_counts")
            if cat_col_val:
                value_counts = df_eda[cat_col_val].value_counts()
                
                # Show top N values
                top_n = st.slider("Show top N values:", min_value=5, max_value=min(50, len(value_counts)), value=10)
                st.dataframe(value_counts.head(top_n).to_frame("Counts"))
                
                st.write(f"**Total unique values:** {len(value_counts)}")
                st.write(f"**Most common value:** {value_counts.index[0]} ({value_counts.iloc[0]} occurrences)")
        else:
            st.info("No categorical columns available.")

    with tabs[3]: # Missing Data
        st.markdown("##### ❓ Missing Data Analysis")
        missing_data = df_eda.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
        
        if len(missing_data) > 0:
            # Calculate missing percentages properly
            missing_counts = missing_data.values.astype(float)
            total_rows = float(len(df_eda))
            missing_percentages = np.round((missing_counts / total_rows) * 100, 2)
            
            missing_df = pd.DataFrame({
                'Column': missing_data.index,
                'Missing Count': missing_data.values,
                'Missing Percentage': missing_percentages
            })
            
            st.dataframe(missing_df)
            
            # Visualize missing data
            fig = px.bar(
                missing_df, 
                x='Column', 
                y='Missing Percentage',
                title="Missing Data Percentage by Column"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("🎉 No missing values found.")
            
    with tabs[4]: # Multivariate Analysis
        st.markdown("##### 🌐 Multivariate Analysis")
        if len(numeric_cols) < 2:
            st.info("Multivariate analysis requires at least two numeric columns.")
        else:
            st.write("**Pair Plot Analysis**")
            
            # Limit selection for performance
            max_cols = min(6, len(numeric_cols))
            selected_cols = st.multiselect(
                "Select numeric columns (max 6 for performance):",
                options=numeric_cols,
                default=numeric_cols[:min(len(numeric_cols), 4)],
                max_selections=max_cols
            )
            
            hue_col = None
            if categorical_cols:
                # Only show categorical columns with reasonable number of unique values
                suitable_cat_cols = []
                for col in categorical_cols:
                    unique_vals = df_eda[col].nunique()
                    if 2 <= unique_vals <= 10:  # Reasonable range for color coding
                        suitable_cat_cols.append(col)
                
                if suitable_cat_cols:
                    hue_col = st.selectbox(
                        "Optional: Select a categorical column to color by (2-10 unique values):",
                        options=[None] + suitable_cat_cols
                    )
            
            if len(selected_cols) >= 2:
                # Check data size for performance warning
                if len(df_eda) > 1000:
                    st.warning("⚠️ Large dataset detected. Pair plot generation may take some time...")
                
                if st.button("Generate Pair Plot", type="primary"):
                    with st.spinner("Generating pair plot..."):
                        try:
                            # Create subset for pair plot
                            plot_cols = selected_cols + ([hue_col] if hue_col else [])
                            plot_data = df_eda[plot_cols].copy()
                            
                            # Remove rows with any missing values for cleaner plots
                            plot_data = plot_data.dropna()
                            
                            if len(plot_data) == 0:
                                st.error("No data available after removing missing values.")
                            else:
                                # Sample data if too large
                                if len(plot_data) > 5000:
                                    plot_data = plot_data.sample(n=5000, random_state=42)
                                    st.info(f"Sampled 5000 rows from {len(df_eda)} for visualization performance.")
                                
                                pair_plot_fig = sns.pairplot(plot_data, hue=hue_col, corner=True)
                                st.pyplot(pair_plot_fig.figure)
                                plt.clf()  # Clear the plot figure after displaying
                        except Exception as e:
                            st.error(f"Error generating pair plot: {str(e)}")
            else:
                st.warning("Please select at least two numeric columns.")
                
            # Additional multivariate analysis
            if len(numeric_cols) >= 2:
                st.write("**Scatter Plot Analysis**")
                col1, col2 = st.columns(2)
                with col1:
                    x_col = st.selectbox("Select X-axis:", numeric_cols, key="scatter_x")
                with col2:
                    y_col = st.selectbox("Select Y-axis:", [col for col in numeric_cols if col != x_col], key="scatter_y")
                
                if x_col and y_col:
                    fig = px.scatter(
                        df_eda, 
                        x=x_col, 
                        y=y_col,
                        color=hue_col if hue_col else None,
                        title=f'{y_col} vs {x_col}',
                        trendline="ols" if hue_col is None else None
                    )
                    st.plotly_chart(fig, use_container_width=True)
    with tabs[5]:
        st.markdown("##### 📦 Outlier Detection (IQR Method)")
        if not numeric_cols:
            st.info("No numeric columns available for outlier detection.")
        else:
            outlier_col = st.selectbox("Select a numeric column to check for outliers:", numeric_cols, key="outlier_col")
            
            if outlier_col:
                col_data = df_eda[outlier_col].dropna()
                
                # Visualize with a box plot
                st.write(f"**Distribution of {outlier_col}**")
                fig = px.box(col_data, y=outlier_col, title=f"Box Plot of {outlier_col}")
                st.plotly_chart(fig, use_container_width=True)

                # Calculate outliers using IQR
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
                
                st.write(f"**Outlier Analysis for {outlier_col}**")
                st.write(f"- Interquartile Range (IQR): **{IQR:.2f}**")
                st.write(f"- Lower Bound (Q1 - 1.5*IQR): **{lower_bound:.2f}**")
                st.write(f"- Upper Bound (Q3 + 1.5*IQR): **{upper_bound:.2f}**")
                
                if not outliers.empty:
                    st.warning(f"Detected **{len(outliers)}** potential outliers.")
                    st.dataframe(outliers.to_frame("Outlier Values"))
                else:
                    st.success("No potential outliers detected based on the IQR method.")