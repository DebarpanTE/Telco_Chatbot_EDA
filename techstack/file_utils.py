import os
import json
import streamlit as st
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
from streamlit.runtime.uploaded_file_manager import UploadedFile
# Card themes and icons
from card_config import CARD_THEMES, ICONS

def select_file_and_sheet(uploaded_files: list[UploadedFile]) -> Tuple[Optional[UploadedFile], Optional[str]]:
    """Select file and sheet from uploaded files"""
    if not uploaded_files:
        return None, None
    
    # File selection
    file_names = [f.name for f in uploaded_files]
    selected_file_name = st.selectbox("📄 Select a file:", file_names)
    
    if not selected_file_name:
        return None, None
    
    # Find the selected file object
    file_obj = next(f for f in uploaded_files if f.name == selected_file_name)
    
    # Sheet selection for Excel files
    if selected_file_name.endswith('.xlsx'):
        try:
            # Read Excel file to get sheet names
            excel_file = pd.ExcelFile(file_obj)
            sheet_names = excel_file.sheet_names
            
            if len(sheet_names) > 1:
                sheet_name = st.selectbox("📊 Select a sheet:", sheet_names)
            else:
                sheet_name = sheet_names[0]
                st.info(f"📊 Using sheet: {sheet_name}")
        except Exception as e:
            st.error(f"Error reading Excel file: {str(e)}")
            return None, None
    else:
        # CSV files don't have sheets
        sheet_name = "CSV_Data"
        st.info("📊 CSV file loaded successfully")
    
    return file_obj, str(sheet_name)
@st.cache_data
def load_sheet(file_obj, sheet_name: str) -> pd.DataFrame:
    """Load data from the selected file and sheet"""
    try:
        if file_obj.name.endswith('.xlsx'):
            df = pd.read_excel(file_obj, sheet_name=sheet_name)
        else:  # CSV
            df = pd.read_csv(file_obj)
        
        # Display basic info about the loaded data
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Rows", len(df))
        with col2:
            st.metric("📈 Columns", len(df.columns))
        with col3:
            st.metric("💾 Size", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return pd.DataFrame()

def get_chat_buffer() -> List[Dict[str, Any]]:
    """Load chat history from JSON file"""
    buffer_file = "output/responses.json"
    
    # Create output directory if it doesn't exist
    os.makedirs("output", exist_ok=True)
    
    try:
        if os.path.exists(buffer_file):
            with open(buffer_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Ensure backward compatibility - convert old format if needed
                if isinstance(data, list) and data:
                    # Check if first item has new format
                    if isinstance(data[0], dict) and 'question' in data[0]:
                        return data
                    else:
                        # Convert old format to new format
                        converted_data = []
                        for item in data:
                            if isinstance(item, dict):
                                converted_data.append({
                                    'question': item.get('query', 'Unknown'),
                                    'answer': item.get('response', 'Unknown'),
                                    'file_name': item.get('file_name', 'Unknown'),
                                    'sheet_name': item.get('sheet_name', 'Unknown'),
                                    'timestamp': item.get('timestamp', datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                                })
                        return converted_data
                return data
        else:
            return []
    except Exception as e:
        st.error(f"Error loading chat history: {str(e)}")
        return []

# Find this function definition (around line 102)
def append_chat(chat_buffer: List[Dict[str, Any]], question: str, answer: str,
                file_obj: Optional[UploadedFile], sheet_name: str, timestamp: Optional[str] = None) -> None:
    """Append new chat item to buffer and save to file"""
    
    if not timestamp:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    new_item = {
        'question': question,
        'answer': answer,
        # The line below is now valid because Pylance knows the type
        'file_name': file_obj.name if file_obj else 'Unknown',
        'sheet_name': sheet_name,
        'timestamp': timestamp
    }
    
    # Add to buffer (keep only last 50 items to prevent excessive memory usage)
    chat_buffer.append(new_item)
    if len(chat_buffer) > 50:
        chat_buffer = chat_buffer[-50:]
    
    # Save to file
    buffer_file = "output/responses.json"
    os.makedirs("output", exist_ok=True)
    
    try:
        with open(buffer_file, 'w', encoding='utf-8') as f:
            json.dump(chat_buffer, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"Error saving chat history: {str(e)}")

def export_chat_as_csv(chat_buffer: List[Dict[str, Any]]) -> str:
    """Export chat history as CSV format"""
    if not chat_buffer:
        return ""
    
    df = pd.DataFrame(chat_buffer)
    return df.to_csv(index=False)

def export_chat_as_excel(chat_buffer: List[Dict[str, Any]]) -> bytes:
    """Export chat history as Excel format"""
    if not chat_buffer:
        return b""
    
    df = pd.DataFrame(chat_buffer)
    
    # Create Excel file in memory
    from io import BytesIO
    output = BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Chat_History', index=False)
        
        # Add a summary sheet
        summary_data = {
            'Metric': ['Total Questions', 'Unique Files', 'Visualization Requests', 'Average Response Length'],
            'Value': [
                len(chat_buffer),
                len(set(item.get('file_name', 'Unknown') for item in chat_buffer)),
                sum(1 for item in chat_buffer if '```' in item.get('answer', '')),
                int(sum(len(item.get('answer', '')) for item in chat_buffer) / len(chat_buffer)) if chat_buffer else 0
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
    
    output.seek(0)
    return output.read()

def search_chat_history(chat_buffer: List[Dict[str, Any]], search_term: str) -> List[Dict[str, Any]]:
    """Search through chat history"""
    if not search_term:
        return chat_buffer
    
    search_term = search_term.lower()
    filtered_results = []
    
    for item in chat_buffer:
        question = item.get('question', '').lower()
        answer = item.get('answer', '').lower()
        file_name = item.get('file_name', '').lower()
        
        if (search_term in question or 
            search_term in answer or 
            search_term in file_name):
            filtered_results.append(item)
    
    return filtered_results

def get_chat_statistics(chat_buffer: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate statistics from chat history"""
    if not chat_buffer:
        return {}
    
    # Basic stats
    total_questions = len(chat_buffer)
    unique_files = len(set(item.get('file_name', 'Unknown') for item in chat_buffer))
    visualization_count = sum(1 for item in chat_buffer if '```' in item.get('answer', ''))
    
    # Response length analysis
    response_lengths = [len(item.get('answer', '')) for item in chat_buffer]
    avg_response_length = sum(response_lengths) / len(response_lengths) if response_lengths else 0
    
    # Question type analysis
    viz_keywords = ['plot', 'chart', 'graph', 'visualize', 'histogram', 'scatter']
    eda_keywords = ['eda', 'statistics', 'explore', 'summary', 'describe']
    
    viz_questions = sum(1 for item in chat_buffer 
                       if any(keyword in item.get('question', '').lower() for keyword in viz_keywords))
    eda_questions = sum(1 for item in chat_buffer 
                       if any(keyword in item.get('question', '').lower() for keyword in eda_keywords))
    
    # Time analysis
    timestamps = [item.get('timestamp') for item in chat_buffer if item.get('timestamp')]
    
    stats = {
        'total_questions': total_questions,
        'unique_files': unique_files,
        'visualization_count': visualization_count,
        'avg_response_length': int(avg_response_length),
        'visualization_questions': viz_questions,
        'eda_questions': eda_questions,
        'general_questions': total_questions - viz_questions - eda_questions,
        'timestamps': timestamps,
        'response_lengths': response_lengths
    }
    
    return stats

def clean_old_chat_files(days_old: int = 7) -> None:
    """Clean up old chat files (optional utility function)"""
    import time
    
    buffer_file = "output/responses.json"
    
    if os.path.exists(buffer_file):
        file_age_days = (time.time() - os.path.getmtime(buffer_file)) / (24 * 3600)
        
        if file_age_days > days_old:
            try:
                os.remove(buffer_file)
                st.info(f"Cleaned up old chat history (>{days_old} days old)")
            except Exception as e:
                st.warning(f"Could not clean old chat file: {str(e)}")