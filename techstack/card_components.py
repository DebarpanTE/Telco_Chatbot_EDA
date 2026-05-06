import streamlit as st
import json
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Optional
import re
from eda import extract_code_blocks,execute_visualization_code,check_for_visualization_request

def extract_code_from_response(response: str) -> List[str]:
    """Extract code blocks from response text"""
    patterns = [
        r'```python\s*\n(.*?)\n```',
        r'```\s*\n(.*?)\n```',
    ]
    
    code_blocks = []
    for pattern in patterns:
        matches = re.findall(pattern, response, re.DOTALL)
        code_blocks.extend(matches)
    
    return code_blocks

def create_chat_card(chat_item: Dict[str, Any], df: pd.DataFrame, card_index: int):
    """Creates an interactive chat card that separates text insights from code and provides a button to execute the code."""
    question = chat_item.get('question', '...')
    answer = chat_item.get('answer', '...')
    file_name = chat_item.get('file_name', '...')
    sheet_name = chat_item.get('sheet_name', '...')
    timestamp = chat_item.get('timestamp', pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
    is_viz_request = chat_item.get('is_viz_request', True)
    mode_used = chat_item.get('mode_used', 'unknown')
    is_data_related = chat_item.get('is_data_related', False)

    with st.container(border=True):
        # Enhanced header with mode indicators
        header_col1, header_col2 = st.columns([3, 1])
        
        with header_col1:
            st.markdown(f"**You:** {question}")
        
        with header_col2:
            # Display mode indicator with appropriate styling
            if mode_used == "sql":
                st.markdown("🔍 **SQL Mode**", help="Question processed using Text-to-SQL conversion")
            elif mode_used == "auto":
                if is_data_related:
                    st.markdown("🤖 **Local AI**", help="Data-related question processed by Ollama")
                else:
                    st.markdown("🌐 **Cloud AI**", help="General question processed by Gemini")
            elif mode_used == "local":
                st.markdown("🤖 **Ollama**", help="Processed by local Ollama model")
            elif mode_used == "gemini":
                st.markdown("🌐 **Gemini**", help="Processed by Google Gemini API")
            else:
                st.markdown("❓ **Unknown**")
        
        st.caption(f"📄 {file_name} | 📊 {sheet_name} | 🕒 {timestamp}")
        st.markdown("---")
        
        # Handle different response types
        if mode_used == "sql":
            # Special handling for SQL responses
            display_sql_response(answer)
        else:
            # Regular response handling
            display_regular_response(answer, df, card_index)

def display_sql_response(answer: str):
    """Special display for SQL query responses"""
    # Check if the response contains SQL queries
    if "```sql" in answer:
        # Split the response into parts
        parts = answer.split("**Query Results:**")
        
        if len(parts) == 2:
            # Display SQL query section
            sql_section = parts[0]
            results_section = parts[1]
            
            st.markdown("**🔍 Generated SQL Query:**")
            # Extract and display SQL code
            sql_pattern = r'```sql\s*\n(.*?)\n```'
            sql_match = re.search(sql_pattern, sql_section, re.DOTALL)
            if sql_match:
                sql_query = sql_match.group(1).strip()
                st.code(sql_query, language="sql")
            
            st.markdown("**📊 Query Results:**")
            # Display results
            if "No results found" in results_section:
                st.info("No results found for this query.")
            else:
                # The results are already in markdown table format
                st.markdown(results_section.strip())
        else:
            # Fallback: display the entire response
            st.markdown(answer)
    else:
        # No SQL formatting, display normally
        st.markdown(answer)

def display_regular_response(answer: str, df: pd.DataFrame, card_index: int):
    """Display regular (non-SQL) responses with code execution capability"""
    clean_answer = answer
    code_blocks = extract_code_blocks(answer)
    
    # Remove code blocks from the text answer
    for code in code_blocks:
        clean_answer = clean_answer.replace(f"```python\n{code}\n```", "").replace(f"```\n{code}\n```", "").strip()

    # If both text and code exist, create tabs
    if clean_answer and code_blocks:
        insight_tab, code_tab = st.tabs(["💡 Insights", "💻 Code"])
        with insight_tab:
            st.write(clean_answer)
        with code_tab:
            for i, code in enumerate(code_blocks):
                st.code(code, language="python")
                # Add a unique key for each button
                if st.button("▶️ Run Code", key=f"run_code_{card_index}_{i}"):
                    with st.spinner("Executing code..."):
                        execute_visualization_code(code, df)
    
    # If only text exists
    elif clean_answer and not code_blocks:
        st.write(clean_answer)
    
    # If only code exists, display it with a run button
    elif code_blocks:
        for i, code in enumerate(code_blocks):
            st.code(code, language="python")
            if st.button("▶️ Run Code", key=f"run_code_{card_index}_{i}"):
                with st.spinner("Executing code..."):
                    execute_visualization_code(code, df)
    else:
        # Fallback: display the raw answer
        st.write(answer)

def display_chat_history(chat_buffer: List, df: pd.DataFrame):
    """Displays the entire chat history with enhanced filtering and search."""
    st.header("📖 Conversation History")
    
    if not chat_buffer:
        st.info("No chat history to display.")
        return
    
    # Enhanced filtering options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Filter by mode
        mode_filter = st.selectbox(
            "Filter by Mode:",
            ["All", "SQL Queries", "Data Analysis", "General Chat", "Visualizations"],
            key="history_mode_filter"
        )
    
    with col2:
        # Search functionality
        search_term = st.text_input("🔍 Search conversations:", key="history_search")
    
    with col3:
        # Sort options
        sort_order = st.selectbox(
            "Sort by:",
            ["Newest First", "Oldest First"],
            key="history_sort"
        )
    
    # Apply filters
    filtered_chats = filter_chat_history(chat_buffer, mode_filter, search_term)
    
    # Apply sorting
    if sort_order == "Oldest First":
        filtered_chats = list(filtered_chats)
    else:
        filtered_chats = list(reversed(filtered_chats))
    
    # Display statistics
    st.info(f"Showing {len(filtered_chats)} of {len(chat_buffer)} conversations")
    
    # Display filtered chat history with a reliable, sequential key
    for i, chat_item in enumerate(filtered_chats): # <--- This is the key change
        create_chat_card(chat_item=chat_item, df=df, card_index=i)

def filter_chat_history(chat_buffer: List[Dict], mode_filter: str, search_term: str) -> List[Dict]:
    """Filter chat history based on mode and search term"""
    filtered = chat_buffer.copy()
    
    # Apply mode filter
    if mode_filter == "SQL Queries":
        filtered = [chat for chat in filtered if chat.get('mode_used') == 'sql']
    elif mode_filter == "Data Analysis":
        filtered = [chat for chat in filtered if chat.get('is_data_related', False) and chat.get('mode_used') != 'sql']
    elif mode_filter == "General Chat":
        filtered = [chat for chat in filtered if not chat.get('is_data_related', False)]
    elif mode_filter == "Visualizations":
        filtered = [chat for chat in filtered if chat.get('is_viz_request', False)]
    
    # Apply search filter
    if search_term:
        search_lower = search_term.lower()
        filtered = [
            chat for chat in filtered 
            if (search_lower in chat.get('question', '').lower() or 
                search_lower in chat.get('answer', '').lower())
        ]
    
    return filtered

def create_summary_card(chat_buffer: List[Dict[str, Any]]):
    """Create an enhanced summary card with mode-specific statistics"""
    
    if not chat_buffer:
        return
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #FF6B6B 0%, #4ECDC4 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 15px 0;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(255, 107, 107, 0.3);
    ">
        <h3 style="margin: 0; color: white;">📊 Enhanced Session Summary</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Calculate enhanced statistics
    total_questions = len(chat_buffer)
    
    # Mode-specific counts
    sql_queries = sum(1 for item in chat_buffer if item.get('mode_used') == 'sql')
    data_questions = sum(1 for item in chat_buffer if item.get('is_data_related', False))
    general_questions = total_questions - data_questions
    visualization_count = sum(1 for item in chat_buffer if '```' in item.get('answer', ''))
    
    # Model usage statistics
    ollama_usage = sum(1 for item in chat_buffer if item.get('mode_used') in ['local', 'auto'] and item.get('is_data_related', False))
    gemini_usage = sum(1 for item in chat_buffer if item.get('mode_used') in ['gemini', 'auto'] and not item.get('is_data_related', False))
    
    files_analyzed = len(set(item.get('file_name', 'Unknown') for item in chat_buffer))
    avg_response_length = sum(len(item.get('answer', '')) for item in chat_buffer) / len(chat_buffer) if chat_buffer else 0
    
    # Display metrics in multiple rows
    st.subheader("📈 Conversation Metrics")
    
    # First row: Basic counts
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📝 Total Questions", total_questions)
    with col2:
        st.metric("🔍 SQL Queries", sql_queries)
    with col3:
        st.metric("📊 Visualizations", visualization_count)
    with col4:
        st.metric("📄 Files Analyzed", files_analyzed)
    
    # Second row: Question types
    st.subheader("🎯 Question Categories")
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        st.metric("📈 Data Analysis", data_questions)
    with col6:
        st.metric("💬 General Chat", general_questions)
    with col7:
        st.metric("🤖 Ollama Usage", ollama_usage)
    with col8:
        st.metric("🌐 Gemini Usage", gemini_usage)
    
    # Third row: Performance metrics
    st.subheader("⚡ Performance Insights")
    col9, col10 = st.columns(2)
    with col9:
        st.metric("📏 Avg Response Length", f"{int(avg_response_length)} chars")
    with col10:
        efficiency_score = round((data_questions / total_questions * 100), 1) if total_questions > 0 else 0
        st.metric("🎯 Data Focus Rate", f"{efficiency_score}%")
    
    # Mode distribution chart
    if total_questions > 0:
        st.subheader("📊 Usage Distribution")
        
        mode_data = {
            'SQL Queries': sql_queries,
            'Data Analysis': data_questions - sql_queries,  # Data questions that aren't SQL
            'General Chat': general_questions,
            'Visualizations': visualization_count
        }
        
        # Create a simple text-based breakdown
        for mode, count in mode_data.items():
            if count > 0:
                percentage = (count / total_questions) * 100
                st.progress(percentage / 100)
                st.caption(f"{mode}: {count} ({percentage:.1f}%)")

def create_mode_indicator(mode_used: str, is_data_related: bool) -> str:
    """Create a visual indicator for the AI mode used"""
    if mode_used == "sql":
        return "🔍 SQL"
    elif mode_used == "auto":
        return "🤖 Data" if is_data_related else "🌐 General"
    elif mode_used == "local":
        return "🤖 Local"
    elif mode_used == "gemini":
        return "🌐 Cloud"
    else:
        return "❓ Unknown"

def export_enhanced_chat_history(chat_buffer: List[Dict[str, Any]]) -> str:
    """Export chat history with enhanced metadata as JSON"""
    enhanced_data = {
        'export_timestamp': datetime.now().isoformat(),
        'total_conversations': len(chat_buffer),
        'summary_statistics': {
            'sql_queries': sum(1 for item in chat_buffer if item.get('mode_used') == 'sql'),
            'data_analysis': sum(1 for item in chat_buffer if item.get('is_data_related', False)),
            'general_chat': sum(1 for item in chat_buffer if not item.get('is_data_related', False)),
            'visualizations': sum(1 for item in chat_buffer if item.get('is_viz_request', False))
        },
        'conversations': chat_buffer
    }
    
    return json.dumps(enhanced_data, indent=2, ensure_ascii=False)