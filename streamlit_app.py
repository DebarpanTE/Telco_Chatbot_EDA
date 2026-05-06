"""
TCL RAG Q&A Chatbot - Main Streamlit Application
A comprehensive data analysis and chatbot application with advanced analytics capabilities.
Enhanced with smart routing between Gemini and Ollama, plus SQL conversion.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime
from typing import List, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Play local file
audio_file = open("C://Users//USER//Downloads//Luke-Bergs-Waesto-Follow-The-Sun(chosic.com).mp3", "rb")
audio_bytes = audio_file.read()
st.audio(audio_bytes, format="audio/mp3")
# Configure Streamlit page
st.set_page_config(
    page_title="TCL RAG Q&A Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add the techstack directory to Python path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'techstack'))

# Import custom modules with error handling
try:
    from techstack.llm import LLMClient, QuestionClassifier
    from techstack.prompt import build as build_prompt
    from techstack.file_utils import select_file_and_sheet, load_sheet, get_chat_buffer, search_chat_history,get_chat_statistics,export_chat_as_csv,export_chat_as_excel
    from techstack.card_components import create_chat_card, display_chat_history, create_summary_card
    from techstack.analytics_ui import display_time_series_analytics, display_feature_analysis, display_machine_learning_analysis, create_analytics_sidebar
    from techstack.eda import show_basic_eda, show_advanced_eda, check_for_visualization_request
    from techstack.cleaning_ui import display_data_cleaning_utility
    MODULES_LOADED = True
except ImportError as e:
    st.error(f"Failed to import a custom module: {e}.")
    MODULES_LOADED = False

# Load custom CSS with error handling
def load_custom_css():
    """Load custom CSS styling"""
    try:
        css_path = os.path.join(os.path.dirname(__file__), 'assets', 'styles.css')
        if os.path.exists(css_path):
            with open(css_path, 'r', encoding='utf-8') as f:
                st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
        else:
            # Fallback inline CSS
            st.markdown("""
            <style>
            .main { font-family: 'Inter', sans-serif; }
            .stButton > button {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 25px;
                font-weight: 500;
            }
            .chat-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 15px;
                padding: 20px;
                margin: 15px 0;
                color: white;
            }
            .sql-mode {
                background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
                color: white;
                border-radius: 10px;
                padding: 10px;
                margin: 10px 0;
            }
            </style>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Could not load custom CSS: {e}")

@st.cache_resource
def get_llm_client(model_name="phi3:mini"):
    return LLMClient(model_name=model_name, use_local=True)

def initialize_session_state():
    """Initialize all session state variables"""
    defaults = {
        'chat_buffer': [],
        'df': pd.DataFrame(),
        'file_obj': None,
        'sheet_name': None,
        'llm_client': None,
        'cache_key': None,
        'current_df': None,
        'current_file_obj': None,
        'current_sheet_name': None,
        'offline_mode': False,
        'sql_mode': False,  # New: SQL conversion mode
        'smart_routing': True  # New: Enable/disable smart routing
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not st.session_state.chat_buffer and MODULES_LOADED:
        st.session_state.chat_buffer = get_chat_buffer()

def setup_sidebar():
    with st.sidebar:
        st.image("assets/tcl_logo.png", width=300)
        st.header("🎛️ Controls")
        
        # Model selection and loading
        model_name = st.selectbox("Select Local Model:", ["phi3:mini", "llama3", "codellama:7b"])
        if st.button("Load Model"):
            with st.spinner(f"Loading {model_name}..."):
                st.session_state.llm_client = get_llm_client(model_name=model_name)
            st.success(f"Model '{model_name}' loaded!")
        
        st.markdown("---")
        
        # File upload section
        uploaded_files = st.file_uploader("Upload Excel/CSV files:", type=['xlsx', 'csv'], accept_multiple_files=True)
        if uploaded_files and MODULES_LOADED:
            file_obj, sheet_name = select_file_and_sheet(uploaded_files)
            if file_obj and sheet_name:
                cache_key = f"{file_obj.name}-{sheet_name}"
                if st.session_state.get('cache_key') != cache_key:
                    st.session_state.df = load_sheet(file_obj, sheet_name)
                    st.session_state.file_obj = file_obj
                    st.session_state.sheet_name = sheet_name
                    st.session_state.cache_key = cache_key
                    st.success(f"Loaded `{sheet_name}`")
        
        st.markdown("---")
        
        # NEW: Smart Routing and SQL Mode Controls
        st.subheader("🧠 AI Mode Settings")
        
        # Smart routing toggle
        st.session_state.smart_routing = st.checkbox(
            "Enable Smart Routing", 
            value=st.session_state.smart_routing,
            help="Automatically choose between Gemini (general) and Ollama (data) based on question type"
        )
        
        # Manual model selection (when smart routing is off)
        if not st.session_state.smart_routing:
            manual_mode = st.radio(
                "Manual Model Selection:",
                ["Local Ollama", "Gemini API"],
                help="Choose which model to use for all questions"
            )
            st.session_state.manual_mode = "local" if manual_mode == "Local Ollama" else "gemini"
        
        # API key status
        api_key_status = "✅ Set" if os.getenv("GOOGLE_API_KEY") else "❌ Missing"
        
        if api_key_status == "❌ Missing":
            st.warning("Set GOOGLE_API_KEY in .env file for general knowledge questions")
        
        st.markdown("---")
        
        # Clean up section
        if st.button("🗑️ Clear Cache and History"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.session_state.chat_buffer = []
            if hasattr(st.session_state, 'llm_client') and st.session_state.llm_client:
                st.session_state.llm_client.cleanup()
            if os.path.exists("output/responses.json"):
                os.remove("output/responses.json")
            st.success("Cache and history cleared!")
            st.rerun()

def create_header():
    """Create the main application header with dynamic status indicators."""
    
    # Display the main title and subtitle
    st.markdown("""
    <div style="text-align: center; padding-bottom: 20px;">
        <h1 style="color: #667eea; margin: 0;">🤖 TCL RAG Q&A Chatbot</h1>
        <p style="color: #666; margin: 5px 0;">Advanced Data Analytics & Visualization Platform with Smart AI Routing</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Status indicators
    status_cols = st.columns(4)
    status_cols[0].metric("Data Status", "Loaded" if not st.session_state.df.empty else "Not Loaded")
    status_cols[1].metric("Local Model", "Ready" if st.session_state.llm_client else "Not Loaded")
    status_cols[2].metric("Gemini API", "Ready" if os.getenv("GOOGLE_API_KEY") else "Not Set")
    status_cols[3].metric("Chat History", f"{len(st.session_state.chat_buffer)} Entries")
    
    st.markdown("---")

def display_chat_interface():
    """Display the enhanced chat interface with SQL mode"""
    
    # Chat mode selection
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.subheader("💬 Chat with Your Data")
    
    with col2:
        # SQL Mode Toggle
        sql_mode_enabled = st.toggle(
            "🔍 SQL Mode", 
            value=st.session_state.get('sql_mode', False),
            help="Enable text-to-SQL conversion"
        )
        st.session_state.sql_mode = sql_mode_enabled
    
    with col3:
        # Smart routing indicator
        if st.session_state.smart_routing:
            st.success("🧠 Smart Routing: ON")
        else:
            st.info("🎛️ Manual Mode")
    
    # Display current mode information
    if st.session_state.sql_mode:
        st.markdown("""
        <div class="sql-mode">
            <strong>🔍 SQL Mode Active</strong><br>
            Ask questions like: "Show me all data where price > 100" or "Count records by category"
        </div>
        """, unsafe_allow_html=True)
    elif st.session_state.smart_routing:
        st.info(""" 
        - Data-related questions → Local Ollama model
        - General knowledge/greetings → Gemini API
        """)
    
    # Chat input and processing
    if not st.session_state.llm_client and not os.getenv("GOOGLE_API_KEY"):
        st.warning("Please load a local model from the sidebar OR set up Google API key to enable chat.")
        return
    
    question = st.chat_input("Ask a question about your data or anything else...")
    
    if question:
        # Determine processing mode
        if st.session_state.sql_mode:
            mode = "sql"
        elif st.session_state.smart_routing:
            mode = "auto"
        else:
            mode = st.session_state.get('manual_mode', 'local')
        
        # Show processing information
        has_data = not st.session_state.df.empty
        is_data_related = QuestionClassifier.is_data_related(question, has_data)
        
        if mode == "auto":
            routing_info = "🤖 Using Ollama (Data)" if is_data_related else "🌐 Using Gemini (General)"
            st.info(f"{routing_info} • Question type: {'Data Analysis' if is_data_related else 'General Knowledge'}")
        elif mode == "sql":
            st.info("🔍 Converting to SQL query...")
        
        # Process the question
        sys_prompt = build_prompt(st.session_state.file_obj, st.session_state.sheet_name) if has_data else ""
        
        with st.spinner("🤖 Thinking..."):
            try:
                answer = st.session_state.llm_client.ask(
                    question, 
                    st.session_state.df, 
                    sys_prompt, 
                    mode
                )
                
                # Determine visualization request for chat history
                is_viz_request = check_for_visualization_request(question)
                
                # Create chat item
                chat_item = {
                    'question': question,
                    'answer': answer,
                    'file_name': st.session_state.file_obj.name if st.session_state.file_obj else 'No File',
                    'sheet_name': st.session_state.sheet_name or 'No Sheet',
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'is_viz_request': is_viz_request,
                    'mode_used': mode,
                    'is_data_related': is_data_related
                }
                
                # Add to chat buffer
                st.session_state.chat_buffer.append(chat_item)
                
                # Export chat history
                export_chat_as_csv(st.session_state.chat_buffer)
                export_chat_as_excel(st.session_state.chat_buffer)
                
            except Exception as e:
                st.error(f"Error processing question: {str(e)}")
    
    # Display chat history
    st.markdown("---")
    for chat in reversed(st.session_state.chat_buffer):
        if isinstance(chat, dict):
            create_enhanced_chat_card(
                chat_item=chat, 
                df=st.session_state.df, 
                card_index=id(chat)
            )

def create_enhanced_chat_card(chat_item: Dict[str, Any], df: pd.DataFrame, card_index: int):
    """Enhanced chat card with mode indicators"""
    question = chat_item.get('question', '...')
    answer = chat_item.get('answer', '...')
    file_name = chat_item.get('file_name', '...')
    sheet_name = chat_item.get('sheet_name', '...')
    timestamp = chat_item.get('timestamp', pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
    mode_used = chat_item.get('mode_used', 'unknown')
    is_data_related = chat_item.get('is_data_related', False)

    with st.container(border=True):
        # Header with mode indicator
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**You:** {question}")
        with col2:
            if mode_used == "sql":
                st.markdown("🔍 **SQL Mode**")
            elif mode_used == "auto":
                if is_data_related:
                    st.markdown("🤖 **Ollama**")
                else:
                    st.markdown("🌐 **Gemini**")
            elif mode_used == "local":
                st.markdown("🤖 **Ollama**")
            elif mode_used == "gemini":
                st.markdown("🌐 **Gemini**")
        
        st.caption(f"📄 {file_name} | 📊 {sheet_name} | 🕒 {timestamp}")
        st.markdown("---")
        
        # Use existing card component functionality
        create_chat_card(chat_item, df, card_index)

def main():
    # Initialize session state
    initialize_session_state()
    setup_sidebar()
    load_custom_css()
    create_header()
    
    st.title("🚀 TCL Advanced Analytics & Q&A Assistant")
    df = st.session_state.df
    
    if df.empty:
        st.info("📁 Please upload a data file using the sidebar to begin data analysis, or start chatting for general questions!")
        
        # Show chat interface even without data for general questions
        if os.getenv("GOOGLE_API_KEY"):
            st.subheader("💬 General Chat")
            st.info("You can ask general knowledge questions, get help, or have a conversation!")
            
            question = st.chat_input("Ask me anything...")
            if question:
                with st.spinner("🌐 Thinking..."):
                    try:
                        # Force Gemini mode for general questions when no data
                        llm_client = LLMClient()
                        answer = llm_client.ask(question, pd.DataFrame(), "", "gemini")
                        
                        chat_item = {
                            'question': question,
                            'answer': answer,
                            'file_name': 'No File',
                            'sheet_name': 'No Sheet',
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'is_viz_request': False,
                            'mode_used': 'gemini',
                            'is_data_related': False
                        }
                        
                        st.session_state.chat_buffer.append(chat_item)
                        
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            
            # Show recent chat history
            if st.session_state.chat_buffer:
                st.markdown("---")
                st.subheader("Recent Conversations")
                for chat in reversed(st.session_state.chat_buffer[-3:]):  # Show last 3
                    create_enhanced_chat_card(chat, pd.DataFrame(), id(chat))
        else:
            st.warning("Set up Google API key in .env file to enable general chat without data.")
        
        return
    
    file_obj = st.session_state.file_obj
    sheet_name = st.session_state.sheet_name

    # Create tabs
    chat_tab, cleaning_tab, eda_tab, analytics_tab, history_tab = st.tabs([
        "💬 Chat", "🧹 Data Cleaning", "📊 Data Overview", 
        "🔬 Advanced Analytics", "📜 History"
    ])
    
    with chat_tab:
        display_chat_interface()
    
    with cleaning_tab:
        display_data_cleaning_utility()
    
    with eda_tab:
        st.header("📊 Exploratory Data Analysis")
        show_basic_eda(df)
        with st.expander("🔍 Show Advanced EDA Report"):
            show_advanced_eda(df)
    
    with analytics_tab:
        st.header("🔬 Advanced Analytics Dashboard")
        analytics_mode = create_analytics_sidebar()
        if analytics_mode == "🕒 Time Series Forecasting":
            display_time_series_analytics(df)
        elif analytics_mode == "🔍 Feature Analysis":
            display_feature_analysis(df)
        elif analytics_mode == "🤖 Machine Learning":
            display_machine_learning_analysis(df)
    
    with history_tab:
        st.header("📖 Conversation Summary & Export")
        display_chat_history(st.session_state.chat_buffer, df)
        create_summary_card(st.session_state.chat_buffer)
        
        # Enhanced export options
        if st.session_state.chat_buffer:
            st.markdown("---")
            st.subheader("💾 Export Options")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                json_data = json.dumps(st.session_state.chat_buffer, indent=2)
                st.download_button(
                    label="📥 Download History (JSON)",
                    data=json_data,
                    file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            
            with col2:
                csv_data = export_chat_as_csv(st.session_state.chat_buffer)
                st.download_button(
                    label="📊 Download History (CSV)",
                    data=csv_data,
                    file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            
            with col3:
                excel_data = export_chat_as_excel(st.session_state.chat_buffer)
                st.download_button(
                    label="📈 Download History (Excel)",
                    data=excel_data,
                    file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        else:
            st.info("No chat history to summarize or export yet.")

if __name__ == "__main__":
    if MODULES_LOADED:
        main()
    else:
        st.error("A critical module failed to load. Please check your `techstack` directory and ensure all dependencies are installed.")