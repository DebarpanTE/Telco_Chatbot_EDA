# techstack/llm.py
import os
import pandas as pd
import re
import sqlite3
import tempfile
import sqlparse
from typing import Tuple, Optional
from dotenv import load_dotenv
import streamlit as st
import google.generativeai as genai
from google.generativeai import types, utils
import json
from pydantic import SecretStr

# CRITICAL: Load environment variables FIRST and EARLY
load_dotenv()

# Initialize Gemini API key immediately
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable is not set")

# API key is passed directly to model initialization (no configure() call needed)

# Import after setting up API key
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.schema import HumanMessage, SystemMessage
except ImportError:
    st.error("Error importing langchain_google_genai. Please ensure it's installed.")

try:
    import ollama
except ImportError:
    st.error("Error importing ollama. Please ensure Ollama is running and installed.")

class QuestionClassifier:
    """Classifies questions as data-related or general knowledge"""
    
    DATA_KEYWORDS = [
        'data', 'dataset', 'dataframe', 'table', 'column', 'row', 'field',
        'analyze', 'analysis', 'statistics', 'stats', 'summary', 'describe',
        'calculate', 'count', 'sum', 'average', 'mean', 'median', 'mode',
        'minimum', 'maximum', 'min', 'max', 'correlation', 'trend',
        'plot', 'chart', 'graph', 'visualize', 'histogram', 'scatter',
        'bar chart', 'line chart', 'pie chart', 'heatmap', 'boxplot',
        'sql', 'query', 'select', 'where', 'group by', 'order by',
        'join', 'filter', 'sort', 'database', 'having', 'total', 'subtotal', 'count',
        'is', 'is not', 'as', 'average', 'ifnull', 'isnull', 'unique', 'distinct', 'check',
        'union', 'intersection', 'set', 'datatype', 'not null', 'per', 'more', 'percent', 'rank',
        'file', 'sheet', 'excel', 'csv', 'upload',
        'filter', 'sort', 'group', 'pivot', 'merge', 'join',
        'clean', 'missing', 'null', 'duplicate',
        'model', 'predict', 'regression', 'classification', 'clustering',
        'train', 'test', 'validation', 'accuracy', 'precision', 'recall', 'f1',
        'feature', 'label', 'target', 'outcome', 'input', 'output',
        'variable', 'independent', 'dependent', 'correlate', 'distribution'
    ]
    
    GENERAL_KEYWORDS = [
        'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening',
        'greetings', 'how are you', 'what\'s up',
        'what is', 'who is', 'when did', 'where is', 'how does', 'why does',
        'tell me about', 'explain', 'definition', 'meaning',
        'news', 'current', 'recent', 'today', 'yesterday', 'latest',
        'thank you', 'thanks', 'please', 'help', 'can you', 'could you', 'would you',
        'goodbye', 'bye', 'see you', 'take care', 'farewell'
    ]
    
    @classmethod
    def is_data_related(cls, question: str, has_data: bool = False) -> bool:
        """Determine if a question is data-related"""
        question_lower = question.lower()
        
        if not has_data and not any(word in question_lower for word in ['data', 'analyze', 'sql', 'chart', 'plot']):
            return False
        
        data_score = sum(1 for keyword in cls.DATA_KEYWORDS if keyword in question_lower)
        general_score = sum(1 for keyword in cls.GENERAL_KEYWORDS if keyword in question_lower)
        
        if data_score > 0 and general_score == 0:
            return True
        
        if data_score > general_score:
            return True
        
        if any(word in question_lower for word in ['this data', 'these data', 'the data', 'my data']):
            return True
        
        data_patterns = [
            r'\b(show|display|list)\s+(?:me\s+)?(?:all|the|top|bottom)',
            r'\b(find|get|retrieve)\s+(?:all|the|records|rows)',
            r'\bcount\s+(?:of|the|all|how\s+many)',
            r'\baverage\s+(?:of|the|for)',
            r'\bsum\s+(?:of|the|all)',
            r'\b(?:how\s+many|number\s+of)\s+(?:records|rows|entries)'
        ]
        
        for pattern in data_patterns:
            if re.search(pattern, question_lower):
                return True
        
        return False

class SQLConverter:
    """Converts natural language to SQL queries"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.db_path = None
        self._setup_temp_database()
    
    def _setup_temp_database(self):
        """Create a temporary SQLite database from the DataFrame"""
        try:
            temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
            self.db_path = temp_db.name
            temp_db.close()
            
            conn = sqlite3.connect(self.db_path)
            df_clean = self.df.copy()
            df_clean.columns = [self._clean_column_name(col) for col in df_clean.columns]
            self.column_mapping = dict(zip(df_clean.columns, self.df.columns))
            df_clean.to_sql('data_table', conn, index=False, if_exists='replace')
            conn.close()
            
        except Exception as e:
            st.error(f"Error setting up database: {e}")
    
    def _clean_column_name(self, col_name: str) -> str:
        """Clean column names to be SQL-compatible"""
        clean_name = re.sub(r'[^a-zA-Z0-9_]', '_', str(col_name))
        clean_name = re.sub(r'_+', '_', clean_name)
        clean_name = clean_name.strip('_')
        if clean_name and clean_name[0].isdigit():
            clean_name = 'col_' + clean_name
        return clean_name if clean_name else 'unknown_col'
    
    def text_to_sql(self, text: str) -> Tuple[str, Optional[pd.DataFrame]]:
        """Convert natural language text to SQL query and execute it"""
        try:
            if not GOOGLE_API_KEY:
                return "Error: Google API key not found", None
            
            schema_info = self._get_schema_info()
            sql_prompt = self._create_sql_prompt(text, schema_info)
            
            # Use Gemini to generate SQL
            try:
                model = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    api_key=SecretStr(GOOGLE_API_KEY)  # Wrap the key in SecretStr
                )
            except Exception as e:
                return f"Error initializing Gemini model: {str(e)}", None
            
            messages = [
                SystemMessage(content=sql_prompt),
                HumanMessage(content=f"Convert this to SQL: {text}")
            ]
            
            try:
                response = model.invoke(messages)
            except Exception as e:
                return f"Error calling Gemini API: {str(e)}", None
            
            if response is None:
                return "The model returned no response.", None

            resp_text = None
            if hasattr(response, 'content') and isinstance(response.content, str):
                resp_text = response.content
            else:
                try:
                    resp_text = str(response)
                except Exception:
                    resp_text = None

            if not resp_text:
                return "The model did not return a valid string response.", None

            parsed_candidates = [resp_text]
            try:
                parsed = json.loads(resp_text)
                if isinstance(parsed, dict):
                    for v in parsed.values():
                        if isinstance(v, str):
                            parsed_candidates.append(v)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, str):
                            parsed_candidates.append(item)
            except Exception:
                pass

            sql_query = None
            for candidate in parsed_candidates:
                sql_query = self._extract_sql_from_response(candidate)
                if sql_query and sql_query.strip().lower().startswith('select'):
                    break

            if not sql_query:
                return "Could not extract a valid SQL query from the model response.", None
            
            result_df = self._execute_sql(sql_query)
            
            if result_df is not None and not result_df.empty:
                result_df = self._restore_column_names(result_df)
            
            return sql_query, result_df
            
        except Exception as e:
            return f"Error generating SQL: {str(e)}", None
    
    def _get_schema_info(self) -> str:
        """Get information about the DataFrame structure"""
        schema_parts = []
        schema_parts.append(f"Table name: data_table")
        schema_parts.append(f"Number of rows: {len(self.df)}")
        schema_parts.append("Columns:")
        
        for i, col in enumerate(self.df.columns):
            clean_col = self._clean_column_name(col)
            dtype = str(self.df[col].dtype)
            unique_count = self.df[col].nunique()
            sample_values = self.df[col].dropna().head(3).tolist()
            schema_parts.append(f"  - {clean_col} (original: '{col}', type: {dtype}): {unique_count} unique values, samples: {sample_values}")
        
        return "\n".join(schema_parts)
    
    def _create_sql_prompt(self, user_text: str, schema_info: str) -> str:
        """Create a prompt for SQL generation"""
        return f"""
You are an expert SQL query generator. Convert natural language questions to SQL queries.

Database Schema:
{schema_info}

Rules:
1. Always use 'data_table' as the table name
2. Generate only SQLite-compatible SQL
3. Include only the SQL query in your response, wrapped in ```sql``` code blocks
4. Use appropriate WHERE, GROUP BY, ORDER BY, and LIMIT clauses as needed
5. For aggregations, use appropriate functions like COUNT, SUM, AVG, MIN, MAX
6. Handle string comparisons case-insensitively when appropriate using LOWER()
7. Use LIMIT 100 for queries that might return many rows unless specifically asked for more
8. Use the cleaned column names shown in the schema (without spaces or special characters)
9. Always end queries with semicolon

Common patterns:
- "Show me all data" → SELECT * FROM data_table LIMIT 100;
- "Count rows" → SELECT COUNT(*) as total_count FROM data_table;
- "Average of column X" → SELECT AVG(column_x) as avg_value FROM data_table;
- "Group by column Y" → SELECT column_y, COUNT(*) as count FROM data_table GROUP BY column_y;
- "Top 10 by column Z" → SELECT * FROM data_table ORDER BY column_z DESC LIMIT 10;
- "Find all entries where column Y contains 'test'" → SELECT * FROM data_table WHERE LOWER(column_y) LIKE '%test%';
- "Show rows where column Y is 'A', 'B', or 'C'" → SELECT * FROM data_table WHERE column_y IN ('A', 'B', 'C');
- "Get records where column X is between 100 and 200" → SELECT * FROM data_table WHERE column_x BETWEEN 100 AND 200;
- "How many rows are missing data in column Y?" → SELECT COUNT(*) FROM data_table WHERE column_y IS NULL;
- "List data where column X > 50 and column Y is 'Active'" → SELECT * FROM data_table WHERE column_x > 50 AND column_y = 'Active';
- "What are the unique values in column Y?" → SELECT DISTINCT column_y FROM data_table;
- "Show the count, sum, and average of column X" → SELECT COUNT(column_x), SUM(column_x), AVG(column_x) FROM data_table;
- "Count records grouped by column Y and Z" → SELECT column_y, column_z, COUNT(*) as count FROM data_table GROUP BY column_y, column_z;
- "Show groups in column Y with more than 10 entries" → SELECT column_y, COUNT(*) as count FROM data_table GROUP BY column_y HAVING COUNT(*) > 10;
- "Sort by column X ascending, then column Y descending" → SELECT * FROM data_table ORDER BY column_x ASC, column_y DESC;
- "Show 10 rows starting from the 21st row" → SELECT * FROM data_table LIMIT 10 OFFSET 20;
- "Categorize column X as 'High', 'Medium', 'Low'" → SELECT column_x, CASE WHEN column_x > 100 THEN 'High' WHEN column_x > 50 THEN 'Medium' ELSE 'Low' END as category FROM data_table;
- "Find rows where column X is above average" → SELECT * FROM data_table WHERE column_x > (SELECT AVG(column_x) FROM data_table);
- "Rank rows by column X" → SELECT *, RANK() OVER (ORDER BY column_x DESC) as rank FROM data_table;
- "What percentage of the total sum of column X is each group in column Y?" → SELECT column_y, SUM(column_x) * 100.0 / (SELECT SUM(column_x) FROM data_table) as percentage FROM data_table GROUP BY column_y;

Convert the following natural language to SQL:
"""
    
    def _extract_sql_from_response(self, response: str) -> str:
        """Extract SQL query from model response"""
        candidates = []
        if not isinstance(response, str):
            try:
                response = str(response)
            except Exception:
                response = ''

        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                for v in parsed.values():
                    if isinstance(v, str):
                        candidates.append(v)
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str):
                        candidates.append(item)
            candidates.append(response)
        except Exception:
            candidates.append(response)

        sql_codeblock_pattern = re.compile(r'```\s*sql\s*\n(.*?)\n```', re.DOTALL | re.IGNORECASE)
        any_codeblock_pattern = re.compile(r'```\s*\n(.*?)\n```', re.DOTALL)
        select_pattern = re.compile(r'(SELECT[\s\S]*?;)', re.IGNORECASE)

        for cand in candidates:
            if not cand:
                continue
            m = sql_codeblock_pattern.search(cand)
            if m:
                return m.group(1).strip()
            m = any_codeblock_pattern.search(cand)
            if m:
                return m.group(1).strip()
            m = select_pattern.search(cand)
            if m:
                query = m.group(1).strip()
                if not query.endswith(';'):
                    query += ';'
                return query

        cleaned = response.strip()
        if cleaned and not cleaned.endswith(';'):
            cleaned += ';'
        return cleaned
    
    def _execute_sql(self, sql_query: str) -> Optional[pd.DataFrame]:
        """Execute SQL query and return results as DataFrame"""
        try:
            if not self.db_path:
                return None
            
            try:
                sqlparse.parse(sql_query)
            except Exception as e:
                st.error(f"Invalid SQL syntax: {e}")
                return None
            
            conn = sqlite3.connect(self.db_path)
            result_df = pd.read_sql_query(sql_query, conn)
            conn.close()
            
            return result_df
            
        except Exception as e:
            st.error(f"Error executing SQL: {e}")
            return None
    
    def _restore_column_names(self, result_df: pd.DataFrame) -> pd.DataFrame:
        """Restore original column names in result DataFrame"""
        try:
            new_columns = []
            for col in result_df.columns:
                if hasattr(self, 'column_mapping') and col in self.column_mapping:
                    new_columns.append(self.column_mapping[col])
                else:
                    new_columns.append(col)
            
            result_df.columns = new_columns
            return result_df
            
        except Exception:
            return result_df
    
    def cleanup(self):
        """Clean up temporary database file"""
        try:
            if self.db_path and os.path.exists(self.db_path):
                os.unlink(self.db_path)
        except Exception:
            pass

class LLMClient:
    """Enhanced LLM client with smart routing and SQL capabilities"""

    def __init__(self, model_name="llama3", use_local=True):
        self.use_local = use_local
        self.model_name = model_name
        self.local_model = None
        self.gemini_model = None
        self.sql_converter = None
        
        # Initialize Gemini model
        try:
            if GOOGLE_API_KEY:
                self.gemini_model = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    api_key=SecretStr(GOOGLE_API_KEY)  # Wrap the key in SecretStr
                )
            else:
                st.warning("Google API key not found. General knowledge questions will not work.")
        except Exception as e:
            st.warning(f"Error initializing Gemini: {e}")

    def ask(self, question: str, df: pd.DataFrame, sys_prompt: str, mode: str = "auto") -> str:
        """Ask a question with smart routing between models"""
        has_data = not df.empty
        
        if mode == "sql":
            return self._handle_sql_conversion(question, df)
        elif mode == "auto":
            if QuestionClassifier.is_data_related(question, has_data):
                return self._ask_local(question, df, sys_prompt)
            else:
                return self._ask_gemini(question, df, sys_prompt)
        elif mode == "local":
            return self._ask_local(question, df, sys_prompt)
        elif mode == "gemini":
            return self._ask_gemini(question, df, sys_prompt)
        else:
            return "Invalid mode specified."

    def _ask_local(self, question: str, df: pd.DataFrame, sys_prompt: str) -> str:
        """Ask question using local Ollama model"""
        try:
            df_head = df.head().to_markdown() if not df.empty else "No data loaded"
            
            messages = [
                {'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': f"Here is the head of the data:\n{df_head}\n\nQuestion: {question}"}
            ]
            
            response = ollama.chat(model=self.model_name, messages=messages)
            
            if 'message' in response and 'content' in response['message'] and isinstance(response['message']['content'], str):
                return response['message']['content']
            else:
                return "The Ollama model returned an invalid or empty response."
                
        except Exception as e:
            # --- MODIFIED BLOCK ---
            # If Ollama fails, just report the error. Do NOT fall back to Gemini.
            error_msg = f"Error connecting to local Ollama model: {e}. Is Ollama running?"
            st.error(error_msg) # Make the error more visible in the UI
            return error_msg
            # --- END OF MODIFIED BLOCK ---
    def _ask_gemini(self, question: str, df: pd.DataFrame, sys_prompt: str) -> str:
        """Ask question using Gemini model"""
        if not self.gemini_model:
            return "Gemini model not available. Please check your Google API key in the .env file."
        
        try:
            if df.empty or not QuestionClassifier.is_data_related(question, not df.empty):
                general_prompt = """You are a helpful AI assistant. Answer general questions, 
                provide information on current events, and engage in normal conversation. 
                If asked about data analysis capabilities, explain that the user can upload 
                data files to unlock advanced analytics features."""
                
                messages = [
                    SystemMessage(content=general_prompt),
                    HumanMessage(content=question)
                ]
            else:
                df_head = df.head(10).to_markdown() if not df.empty else "No data available"
                messages = [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=f"Here is a preview of the data:\n{df_head}\n\nQuestion: {question}")
                ]
            
            response = self.gemini_model.invoke(messages)
            if response.content:
                return str(response.content)
            else:
                return "The request could not be completed. The model's response was filtered for safety reasons."
                
        except Exception as e:
            return f"Error with Gemini API: {str(e)}. Please verify your API key and internet connection."

    def _handle_sql_conversion(self, question: str, df: pd.DataFrame) -> str:
        """Handle SQL conversion requests"""
        if df.empty:
            return "Please upload data first to use the SQL converter."
        
        if not GOOGLE_API_KEY:
            return "Error: Google API key not found. SQL conversion requires a valid API key."
        
        try:
            if not self.sql_converter:
                self.sql_converter = SQLConverter(df)
            
            sql_query, result_df = self.sql_converter.text_to_sql(question)
            
            if result_df is not None:
                response_parts = [
                    f"**Generated SQL Query:**",
                    f"```sql\n{sql_query}\n```",
                    "",
                    f"**Query Results:**"
                ]
                
                if len(result_df) > 0:
                    if len(result_df) > 20:
                        response_parts.append(f"Showing first 20 rows of {len(result_df)} total results:")
                        response_parts.append(result_df.head(20).to_markdown(index=False))
                        response_parts.append(f"\n*Note: {len(result_df) - 20} more rows available*")
                    else:
                        response_parts.append(result_df.to_markdown(index=False))
                    
                    numeric_cols = result_df.select_dtypes(include=['number']).columns
                    if len(numeric_cols) > 0:
                        response_parts.append("\n**Quick Statistics:**")
                        for col in numeric_cols[:3]:
                            response_parts.append(f"- {col}: Count={result_df[col].count()}, Mean={result_df[col].mean():.2f}, Min={result_df[col].min()}, Max={result_df[col].max()}")
                else:
                    response_parts.append("No results found.")
                
                return "\n".join(response_parts)
            else:
                return f"**Generated SQL Query:**\n```sql\n{sql_query}\n```\n\n**Error:** Could not execute query."
                
        except Exception as e:
            return f"Error in SQL conversion: {str(e)}"
    
    def cleanup(self):
        """Clean up resources"""
        if self.sql_converter:
            self.sql_converter.cleanup()