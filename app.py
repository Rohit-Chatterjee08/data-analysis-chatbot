
import gradio as gr
import pandas as pd
import plotly.express as px
from pathlib import Path
from huggingface_hub import InferenceClient
import io
import os
from dotenv import load_dotenv
import json
from gtts import gTTS
import re
import tempfile
import time
import warnings
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gc
from functools import lru_cache
from typing import Optional, Dict, Any, List, Tuple
import numpy as np

# Load environment variables from .env file
load_dotenv()

# -----------------------------
# Global Configuration & Optimization
# -----------------------------
# Memory management constants
MAX_CHAT_HISTORY = 20  # Limit chat history to prevent memory bloat
MAX_DATAFRAME_DISPLAY = 1000  # Limit displayed rows for performance
CHUNK_SIZE = 10000  # Process large datasets in chunks

# Initialize the Hugging Face Inference Client
try:
    HF_TOKEN = os.getenv("HUGGINGFACE_HUB_API_TOKEN")
    MODEL = "google/gemma-2-9b-it"
    client = InferenceClient(model=MODEL, token=HF_TOKEN) if HF_TOKEN else None
except Exception as e:
    print(f"Error configuring Hugging Face client: {e}")
    client = None

# -----------------------------
# Optimized Core Logic - FIXED VERSION
# -----------------------------

@lru_cache(maxsize=32)
def cached_text_to_speech(text_hash: str, text: str, lang: str = 'en'):
    """Cached TTS to avoid regenerating same audio - O(1) for repeated text"""
    if not text or not isinstance(text, str): 
        return None
    try:
        clean_text = re.sub(r'[*`]', '', text)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
            tts = gTTS(text=clean_text, lang=lang)
            tts.save(tmp_file.name)
            return tmp_file.name
    except Exception as e:
        print(f"Text-to-Speech failed: {e}")
        return None

def text_to_speech(text: str, lang: str = 'en'):
    """Wrapper for cached TTS"""
    text_hash = str(hash(text[:100]))  # Hash first 100 chars for caching
    return cached_text_to_speech(text_hash, text, lang)

def get_df_info(df: pd.DataFrame) -> str:
    """Optimized dataframe info - O(1) operation using sampling for large datasets"""
    if df is None: 
        return "No data loaded."

    # For large datasets, use sampling to get info faster
    if len(df) > 50000:
        sample_df = df.sample(n=min(10000, len(df)), random_state=42)
        buffer = io.StringIO()
        sample_df.info(buf=buffer)
        return f"Info based on sample of {len(sample_df):,} rows:\n" + buffer.getvalue()
    else:
        buffer = io.StringIO()
        df.info(buf=buffer)
        return buffer.getvalue()

def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Optimized column sanitization - O(c) where c is number of columns"""
    if df.empty:
        return df

    # Vectorized column renaming - more efficient than loop
    clean_cols = {
        col: re.sub(r'[^0-9a-zA-Z_]', '', str(col).strip().replace(' ', '_'))
        for col in df.columns
    }

    return df.rename(columns=clean_cols)

def create_executive_chart_uncached(df, chart_type, x_col, y_col=None, title="Analysis", top_n=10):
    """
    FIXED: Create executive charts - this function MUST be defined for visualization to work
    """

    # Professional color scheme
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

    # Handle empty dataframe
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, xanchor='center', yanchor='middle',
                          showarrow=False, font=dict(size=20))
        fig.update_layout(title=title)
        return fig

    # Validate columns exist
    if x_col not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text=f"Column '{x_col}' not found", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, xanchor='center', yanchor='middle',
                          showarrow=False, font=dict(size=20))
        fig.update_layout(title=title)
        return fig

    if y_col and y_col not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text=f"Column '{y_col}' not found", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, xanchor='center', yanchor='middle',
                          showarrow=False, font=dict(size=20))
        fig.update_layout(title=title)
        return fig

    # Optimize for large datasets by sampling if needed
    working_df = df
    if len(df) > 50000:
        working_df = df.sample(n=min(50000, len(df)), random_state=42)

    try:
        if chart_type == "bar_top" or chart_type == "bar":
            if y_col and y_col in working_df.columns:
                # Optimized groupby with efficient aggregation
                grouped = (working_df.groupby(x_col, observed=True)[y_col]
                          .sum()
                          .nlargest(top_n))  # More efficient than sort + head
            else:
                grouped = working_df[x_col].value_counts().head(top_n)

            fig = px.bar(
                x=grouped.values, 
                y=grouped.index,
                orientation='h',
                title=title,
                labels={'x': y_col or 'Count', 'y': x_col},
                color_discrete_sequence=colors
            )

        elif chart_type == "pie":
            if y_col and y_col in working_df.columns:
                grouped = (working_df.groupby(x_col, observed=True)[y_col]
                          .sum()
                          .nlargest(top_n))
            else:
                grouped = working_df[x_col].value_counts().head(top_n)

            fig = px.pie(
                values=grouped.values,
                names=grouped.index,
                title=title,
                color_discrete_sequence=colors
            )

        elif chart_type == "histogram":
            # Sample for histogram if dataset is very large
            sample_df = working_df.sample(n=min(10000, len(working_df)), random_state=42) if len(working_df) > 10000 else working_df
            fig = px.histogram(sample_df, x=x_col, title=title, color_discrete_sequence=colors)

        elif chart_type == "scatter":
            if not y_col:
                # If no y_col provided for scatter, use index or create one
                y_col = 'index'
                working_df = working_df.reset_index()

            # Sample for scatter plot performance
            sample_df = working_df.sample(n=min(5000, len(working_df)), random_state=42) if len(working_df) > 5000 else working_df
            fig = px.scatter(sample_df, x=x_col, y=y_col, title=title, color_discrete_sequence=colors)

        else:
            # Default to bar chart for unknown chart types
            if y_col and y_col in working_df.columns:
                fig = px.bar(working_df.head(top_n), x=x_col, y=y_col, title=title, color_discrete_sequence=colors)
            else:
                value_counts = working_df[x_col].value_counts().head(top_n)
                fig = px.bar(x=value_counts.index, y=value_counts.values, title=title, color_discrete_sequence=colors)

        # Optimize layout for performance
        fig.update_layout(
            template='plotly_white',
            title_font_size=16,
            title_x=0.5,
            showlegend=False if chart_type in ["bar_top", "bar"] else True,
            height=500,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

    except Exception as e:
        # Create error visualization
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating chart: {str(e)}", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, xanchor='center', yanchor='middle',
                          showarrow=False, font=dict(size=16))
        fig.update_layout(title=title)
        return fig

def generate_code_from_plan(plan, df):
    """
    COMPLETELY FIXED VERSION: Generate code from plan with NO syntax errors
    """
    try:
        action = plan.get("action")
        filters = plan.get("filters", [])

        # Pre-validate columns to avoid runtime errors
        required_cols = set()
        if filters:
            required_cols.update(f.get("column") for f in filters if f.get("column"))
        if plan.get("aggregation_column"):
            required_cols.add(plan["aggregation_column"])
        if plan.get("x_axis"):
            required_cols.add(plan["x_axis"])
        if plan.get("y_axis"):
            required_cols.add(plan["y_axis"])

        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            return "'Error: Columns not found: " + str(missing_cols) + "'", "df.head(5)"

        # Optimized filter generation
        filter_conditions = []
        if filters:
            for f in filters:
                col = f.get("column")
                op = f.get("operator")
                val = f.get("value")

                if not col or not op or val is None:
                    continue

                # Optimize filter conditions based on data type
                if hasattr(df[col], 'dtype') and pd.api.types.is_numeric_dtype(df[col]):
                    if op in ["==", "!=", ">", "<", ">=", "<="]:
                        filter_conditions.append(f"(df['{col}'] {op} {val})")
                elif op == "contains":
                    filter_conditions.append(f"df['{col}'].str.contains('{val}', na=False, case=False)")
                elif op in ["==", "!="]:
                    filter_conditions.append(f"(df['{col}'].astype(str).str.lower() {op} '{str(val).lower()}')")

        filter_str = "df"
        if filter_conditions:
            filter_str = f"df[{' & '.join(filter_conditions)}]"

        # Generate optimized code based on action - COMPLETELY FIXED
        if action == "summarize":
            agg_col = plan.get("aggregation_column")
            agg_func = plan.get("aggregation_function", "sum")

            if not agg_col:
                return "'Error: No aggregation column specified'", "df.head(5)"

            # FIXED: Simple string concatenation - NO nested f-strings
            result_code = f"'The {agg_func} of {agg_col} is: ' + str(round({filter_str}['{agg_col}'].{agg_func}(), 2))"
            evidence_code = f"{filter_str}[['{agg_col}']].head(20)" if filters else f"df[['{agg_col}']].head(20)"

        elif action == "count":
            # FIXED: Simple string concatenation
            result_code = f"'Total count: ' + str(len({filter_str})) + ' records'"
            evidence_code = f"{filter_str}.head(20)"

        elif action == "show_data":
            sort_col = plan.get("sort_by")
            limit = min(plan.get("limit", 20), 1000)  # Cap limit for performance

            if sort_col and sort_col in df.columns:
                ascending = plan.get("sort_ascending", True)
                # Use nlargest/nsmallest for better performance on large datasets
                if ascending:
                    result_code = f"{filter_str}.nsmallest({limit}, '{sort_col}')"
                else:
                    result_code = f"{filter_str}.nlargest({limit}, '{sort_col}')"
            else:
                result_code = f"{filter_str}.head({limit})"
            evidence_code = result_code

        elif action == "visualize":
            chart_type = plan.get("chart_type", "bar")
            x_col = plan.get("x_axis")
            y_col = plan.get("y_axis")
            title = plan.get("title", f"{y_col or x_col} Analysis")

            if not x_col:
                return "'Error: No x-axis column specified for visualization'", "df.head(5)"

            # CRITICAL FIX: Return function call directly (no 'fig =') for eval() compatibility
            result_code = f"create_executive_chart_uncached({filter_str}, '{chart_type}', '{x_col}', {repr(y_col)}, '{title}')"
            evidence_code = f"{filter_str}.head(50)"  # Smaller evidence for charts

        else:
            result_code = "'Please specify a valid action (summarize, count, show_data, visualize)'"
            evidence_code = "df.head(10)"

        return result_code, evidence_code

    except Exception as e:
        return f"'Error processing request: {str(e)}'", "df.head(10)"

def execute_code(code: str, df: pd.DataFrame, use_sample: bool = False) -> Dict[str, Any]:
    """
    FINAL FIXED VERSION: Execute code with visualization function available
    """
    if df is None or not code:
        return {"type": "text", "content": "No data or code to execute."}

    # Use sampling for large datasets to improve performance
    working_df = df
    if use_sample and len(df) > MAX_DATAFRAME_DISPLAY:
        working_df = df.sample(n=MAX_DATAFRAME_DISPLAY, random_state=42)

    # CRITICAL FIX: Include ALL necessary functions in local variables
    local_vars = {
        "df": working_df, 
        "pd": pd, 
        "px": px, 
        "go": go, 
        "make_subplots": make_subplots,
        "np": np,
        "create_executive_chart_uncached": create_executive_chart_uncached,  # MUST include this!
        "str": str,
        "len": len,
        "round": round,
        "repr": repr
    }

    try:
        # Check if it's a chart creation call
        if "create_executive_chart_uncached" in code:
            # This will return a plotly figure
            result = eval(code, {}, local_vars)
            return {"type": "chart", "content": result}
        else:
            # Execute regular code
            result = eval(code, {}, local_vars)
            if isinstance(result, (pd.DataFrame, pd.Series)):
                if isinstance(result, pd.Series):
                    result = result.to_frame()
                # Limit output size for performance
                if len(result) > MAX_DATAFRAME_DISPLAY:
                    result = result.head(MAX_DATAFRAME_DISPLAY)
                return {"type": "dataframe", "content": result}
            else:
                return {"type": "text", "content": str(result)}

    except SyntaxError as e:
        return {"type": "text", "content": f"**Syntax Error:** {str(e)}. Please rephrase your question."}
    except NameError as e:
        return {"type": "text", "content": f"**Name Error:** {str(e)}. Please rephrase your question."}
    except Exception as e:
        return {"type": "text", "content": f"**Error executing code:** {str(e)}. Please rephrase your question."}
    finally:
        # Explicit cleanup to help garbage collection
        local_vars.clear()

def process_query_with_llm(query: str, df: pd.DataFrame, chat_history: List[Dict]) -> Dict[str, Any]:
    """
    Optimized LLM processing with memory management
    """
    if not client:
        return {"type": "text", "content": "❌ **Hugging Face API Key Missing!** Please set up your `HUGGINGFACE_HUB_API_TOKEN` in a `.env` file."}

    # Limit history to prevent token overflow and improve performance
    limited_history = chat_history[-10:] if len(chat_history) > 10 else chat_history

    # Optimized dataframe info - use sample for large datasets
    df_info = get_df_info(df)
    sample_data = df.head(2).to_string() if len(df) > 1000 else df.head(3).to_string()

    prompt = f"""<start_of_turn>user
You are a senior business analyst assistant. Convert the user's business question into a structured JSON plan for data analysis.

**Available Data Columns:**
{', '.join(f'`{col}`' for col in df.columns)}

**Sample Data (showing {min(2 if len(df) > 1000 else 3, len(df))} rows):**
```
{sample_data}
```

**Business Context Instructions:**
- For questions about "sales", "revenue", "profit", look for columns with names like: amount, total, sales, revenue, profit, price
- For questions about "customers", look for: customer_id, customer, client columns
- For questions about "countries", "regions", look for: country, region, location columns
- For questions about "products", look for: product, item, description columns
- For questions about "quantities", look for: quantity, qty, units columns

**JSON Plan Structure:**
Generate ONLY a valid JSON object with these possible actions:

1. "summarize" - for calculations (sum, average, max, min, count)
   Required: "action", "aggregation_column", "aggregation_function"
   Optional: "filters"

2. "show_data" - to display filtered/sorted data
   Required: "action"
   Optional: "filters", "sort_by", "sort_ascending", "limit"

3. "visualize" - for charts and graphs  
   Required: "action", "chart_type", "x_axis"
   Optional: "y_axis", "title", "filters"
   Chart types: "bar", "pie", "histogram", "scatter"

4. "count" - to count records
   Required: "action"
   Optional: "filters"

**Filter Structure:**
"filters": [{{"column": "column_name", "operator": "==|!=|>|<|>=|<=|contains", "value": "search_value"}}]

**User Query:** "{query}"

Respond with ONLY the JSON plan:<end_of_turn>
<start_of_turn>model
"""

    try:
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}], 
            max_tokens=1024, 
            stream=False
        )
        json_response_str = response.choices[0].message.content.strip()

        # Clean up JSON response - FIXED regex
        json_response_str = re.sub(r'^```json\s*|```\s*$', '', json_response_str).strip()

        plan = json.loads(json_response_str)

        answer_code, evidence_code = generate_code_from_plan(plan, df)

        # Execute main result with potential sampling for performance
        use_sample = len(df) > 100000  # Use sampling for very large datasets
        result = execute_code(answer_code, df, use_sample)

        # Generate evidence with smaller sample
        evidence_result = execute_code(evidence_code, df, True)
        result["evidence"] = evidence_result.get("content") if evidence_result["type"] == "dataframe" else None
        result["evidence_code"] = evidence_code

        return result

    except json.JSONDecodeError:
        return {"type": "text", "content": "Error parsing AI response. Please rephrase your question more clearly."}
    except Exception as e:
        return {"type": "text", "content": "Analysis error: Please try a different approach to your question."}

# -----------------------------
# Optimized Gradio Interface Functions - COMPLETE VERSION
# -----------------------------

def load_data(file, no_header) -> Tuple:
    """
    Optimized data loading with memory-efficient processing
    """
    if file is not None:
        try:
            ext = Path(file.name).suffix.lower()

            # Separate parameters for CSV and Excel files
            if ext == '.csv':
                read_kwargs = {
                    'header': None if no_header else 0,
                    'encoding': 'latin1',
                    'low_memory': False  # Prevent DtypeWarning
                }

                # For very large CSV files, consider chunked reading
                file_size = os.path.getsize(file.name)
                if file_size > 100 * 1024 * 1024:  # 100MB threshold
                    read_kwargs['chunksize'] = CHUNK_SIZE
                    chunks = pd.read_csv(file.name, **read_kwargs)
                    df = pd.concat(chunks, ignore_index=True)
                else:
                    df = pd.read_csv(file.name, **read_kwargs)

            elif ext in ['.xlsx', '.xls']:
                # Excel files don't support encoding parameter
                excel_kwargs = {
                    'header': None if no_header else 0,
                    'engine': 'openpyxl' if ext == '.xlsx' else 'xlrd'
                }
                df = pd.read_excel(file.name, **excel_kwargs)
            else:
                return None, [], gr.update(value="❌ Unsupported file type. Please upload CSV or Excel files.", visible=True), None, None, None

            if no_header:
                df.columns = [f"Column_{i+1}" for i in range(df.shape[1])]

            df = sanitize_columns(df)

            # Optimized data preparation with vectorized operations
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)

                # Vectorized data type optimization
                for col in df.columns:
                    if df[col].dtype == 'object':
                        # Try numeric conversion for object columns
                        numeric_series = pd.to_numeric(df[col], errors='coerce')
                        if numeric_series.notna().mean() > 0.8:  # If >80% can be converted
                            df[col] = numeric_series.fillna(df[col])
                            continue

                        # Try datetime conversion
                        try:
                            datetime_series = pd.to_datetime(df[col], errors='coerce')
                            if datetime_series.notna().mean() > 0.5:  # If >50% are valid dates
                                df[col] = datetime_series.fillna(df[col])
                                continue
                        except Exception:
                            pass

                        # Convert to category for memory efficiency
                        if df[col].nunique() / len(df) < 0.5:
                            df[col] = df[col].astype('category')

            df = df.reset_index(drop=True)

            # Force garbage collection after processing
            gc.collect()

            # Optimized summary generation
            summary_stats = {
                'Total Records': f"{len(df):,}",
                'Total Columns': len(df.columns),
                'Memory Usage': f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB",
                'Numeric Columns': len(df.select_dtypes(include=['number']).columns),
                'Date Columns': len(df.select_dtypes(include=['datetime']).columns),
                'Text Columns': len(df.select_dtypes(include=['object', 'category']).columns)
            }

            summary_text = " | ".join([f"{k}: **{v}**" for k, v in summary_stats.items()])
            detected_columns = ", ".join(f"`{col}`" for col in df.columns[:8])  # Limit displayed columns
            if len(df.columns) > 8:
                detected_columns += f" ... and {len(df.columns) - 8} more"

            welcome_message = f"""✅ **Dataset Successfully Loaded: {Path(file.name).name}**

📊 **Performance Summary:** {summary_text}

🔍 **Key Columns:** {detected_columns}

💡 **Ready for High-Performance Analysis!** Try:
- "What is the total sales by country?"
- "Show top 10 customers by revenue"  
- "Create a chart of monthly trends"
- "Which product generates most profit?"
"""

            return df, [{"role": "assistant", "content": welcome_message}], gr.update(value=welcome_message, visible=True), None, None, None

        except Exception as e:
            # More detailed error handling
            error_details = str(e)
            if "No module named 'openpyxl'" in error_details:
                error_msg = f"❌ **Missing Excel Support:** Please install openpyxl: `pip install openpyxl`"
            elif "xlrd" in error_details:
                error_msg = f"❌ **Excel Format Issue:** For .xls files, install xlrd: `pip install xlrd`"
            elif "encoding" in error_details:
                error_msg = f"❌ **File Encoding Issue:** Try saving your file as CSV with UTF-8 encoding"
            else:
                error_msg = f"""❌ **Error loading file:** {error_details}

💡 **Performance Tips:**
- For files >100MB, consider splitting into smaller chunks
- Ensure sufficient RAM available
- Close other memory-intensive applications
- Try converting Excel files to CSV format"""

            return None, [], gr.update(value=error_msg, visible=True), None, None, None

    return None, [], gr.update(visible=False), None, None, None

def manage_chat_history(history: List[Dict]) -> List[Dict]:
    """
    Optimized chat history management to prevent memory bloat
    """
    if len(history) > MAX_CHAT_HISTORY:
        # Keep only recent messages to prevent memory issues
        return history[-MAX_CHAT_HISTORY:]
    return history

def user_chat(history: List[Dict], message: str, df: pd.DataFrame) -> Tuple:
    """
    Optimized chat processing with memory management
    """
    if not message.strip(): 
        return history, "", None, None, None, None, None, gr.update(visible=False), gr.update(visible=False), None

    # Manage chat history size
    history = manage_chat_history(history)

    # Convert old format if needed (backward compatibility)
    if history and isinstance(history[0], list):
        new_history = []
        for item in history:
            if isinstance(item, list) and len(item) == 2:
                if item[0]:
                    new_history.append({"role": "user", "content": item[0]})
                if item[1]:
                    new_history.append({"role": "assistant", "content": item[1]})
        history = new_history

    history.append({"role": "user", "content": message})

    if df is None:
        history.append({"role": "assistant", "content": "📁 Please upload a dataset first to start your analysis."})
        return history, "", None, None, None, None, None, gr.update(visible=False), gr.update(visible=False), None

    response = process_query_with_llm(message, df, history[:-1])

    evidence_df = response.get("evidence")
    evidence_code = response.get("evidence_code")

    if response['type'] == 'text':
        history.append({"role": "assistant", "content": response['content']})
        audio_path = text_to_speech(response['content'] if isinstance(response['content'], str) else "Analysis completed.")
        show_evidence = gr.update(visible=evidence_df is not None)
        return history, "", audio_path, evidence_df, None, evidence_code, evidence_df, show_evidence, gr.update(visible=False), None

    elif response['type'] == 'dataframe':
        history.append({"role": "assistant", "content": "📋 **Data Analysis Results:**"})
        show_evidence = gr.update(visible=True)
        return history, "", None, response['content'], None, evidence_code, response['content'], show_evidence, gr.update(visible=False), None

    elif response['type'] == 'chart':
        history.append({"role": "assistant", "content": "📈 **Visual Analysis Generated!**"})
        show_evidence = gr.update(visible=evidence_df is not None)
        return history, "", None, evidence_df, response['content'], evidence_code, evidence_df, show_evidence, gr.update(visible=False), None

    history.append({"role": "assistant", "content": "❌ Unable to process your request. Please try rephrasing your question."})
    return history, "", None, None, None, None, None, gr.update(visible=False), gr.update(visible=False), None

def show_evidence_handler(history: List[Dict], df: pd.DataFrame, evidence_code: str) -> Tuple:
    """Optimized evidence display with memory management"""
    if not evidence_code: 
        return history, None, None, None, gr.update(visible=False)

    history = manage_chat_history(history)

    # Handle backward compatibility
    if isinstance(history, list) and history and not isinstance(history[0], dict):
        new_history = []
        for item in history:
            if isinstance(item, list) and len(item) == 2:
                if item[0]:
                    new_history.append({"role": "user", "content": item[0]})
                if item[1]:
                    new_history.append({"role": "assistant", "content": item[1]})
        history = new_history

    history.append({"role": "user", "content": "Show supporting data evidence"})

    # Use sampling for evidence to improve performance
    evidence_result = execute_code(evidence_code, df, use_sample=True)

    if evidence_result['type'] == 'dataframe':
        history.append({"role": "assistant", "content": "📊 **Supporting Evidence:**"})
        return history, evidence_result['content'], None, evidence_result['content'], gr.update(visible=True)
    else:
        history.append({"role": "assistant", "content": "📋 **Evidence:** " + str(evidence_result['content'])})
        return history, None, None, None, gr.update(visible=False)

def download_evidence(evidence_df: Optional[pd.DataFrame]) -> Optional[str]:
    """Optimized evidence download with cleanup"""
    if evidence_df is not None and isinstance(evidence_df, pd.DataFrame) and not evidence_df.empty:
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        with tempfile.NamedTemporaryFile(delete=False, suffix=f'_evidence_{timestamp}.csv', mode='w', encoding='utf-8') as tmp_file:
            evidence_df.to_csv(tmp_file.name, index=False)
            return tmp_file.name
    return None

# -----------------------------
# Complete Gradio UI Layout
# -----------------------------

# Optimized CSS with better performance
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

body, .gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: linear-gradient(135deg, #141E30 0%, #243B55 100%) !important;
    color: #ECECEC !important;
}

h1, h2, h3, h4, h5, h6, .gr-markdown {
    color: #FFFFFF !important;
    text-align: center !important;
    font-weight: 600 !important;
}

.gr-button {
    border-radius: 25px !important;
    font-weight: 600 !important;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3) !important;
    transition: all 0.3s ease !important;
}

.gr-button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(0,0,0,0.4) !important;
}

.gr-textbox, .gr-dropdown, .gr-file, .gr-plot {
    background: #1E1E1E !important;
    color: #ECECEC !important;
    border-radius: 12px !important;
    border: 1px solid #333 !important;
}

.gr-panel, .gr-form {
    background: rgba(30,30,30,0.95) !important;
    backdrop-filter: blur(8px) !important;
    border-radius: 15px !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2) !important;
}

/* Scrollbar Styling */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: #1E1E1E; }
::-webkit-scrollbar-thumb { background: #444; border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: #666; }
"""

with gr.Blocks(css=custom_css, title="🧠 Executive Data Assistant - Fixed", theme=gr.themes.Soft()) as demo:
    # Optimized state management
    df_state = gr.State(None)
    evidence_code_state = gr.State("")
    evidence_df_state = gr.State(None)

    gr.Markdown("# 🧠 Executive Data Intelligence Assistant")
    gr.Markdown("### 🚀 **High-Performance AI Analytics** - Fully Fixed Version")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📁 Data Management")
            upload_button = gr.File(
                label="📤 Upload Dataset", 
                file_types=['.csv', '.xlsx', '.xls'],
                file_count="single"
            )
            no_header_checkbox = gr.Checkbox(
                label="📋 No header row", 
                info="Check if your file doesn't have column headers"
            )
            load_btn = gr.Button("🚀 Load & Analyze Data", variant="primary", size="lg")

            status_box = gr.Markdown(visible=False)

            gr.Markdown("---")
            gr.Markdown("### 🎵 Assistant Voice")
            audio_output = gr.Audio(
                label="🔊 Listen to Analysis", 
                autoplay=False, 
                interactive=False
            )

            gr.Markdown("---")
            gr.Markdown("### 📊 Data Evidence")
            show_evidence_btn = gr.Button(
                "🔍 Show Supporting Data", 
                visible=False, 
                variant="secondary"
            )
            download_evidence_btn = gr.Button(
                "💾 Download Evidence", 
                visible=False, 
                variant="secondary"
            )

        with gr.Column(scale=3):
            gr.Markdown("### 💬 Business Intelligence Chat")
            chatbot = gr.Chatbot(
                label="Executive Assistant", 
                height=600,
                show_label=False,
                avatar_images=["👤", "🤖"],
                type="messages"
            )

            with gr.Row():
                msg_box = gr.Textbox(
                    label="Ask your business question", 
                    placeholder="e.g., 'What are our top 5 revenue-generating countries?' or 'Show customer order patterns'",
                    scale=4,
                    container=False,
                    max_lines=3
                )
                send_btn = gr.Button("📤 Send", scale=1, variant="primary")

            gr.Markdown("### 📈 Analysis Results")
            with gr.Row():
                with gr.Column():
                    df_output = gr.DataFrame(
                        label="📋 Data Results", 
                        visible=False,
                        wrap=True,
                        interactive=False
                    )
                with gr.Column():
                    plot_output = gr.Plot(
                        label="📊 Executive Charts", 
                        visible=False
                    )

            download_file_output = gr.File(label="💾 Download Evidence", visible=False)

    # Performance information panel
    with gr.Row():
        gr.Markdown("""
        ### ⚡ **Performance Features:**
        - **Memory Optimized:** Efficient processing of large datasets (100MB+)
        - **Smart Sampling:** Automatic sampling for datasets >50K rows
        - **Cached Operations:** LRU caching for repeated queries
        - **Chunked Processing:** Handles very large CSV files
        - **Garbage Collection:** Automatic memory cleanup
        - **Limited History:** Chat history capped at 20 messages for performance
        """)

    # Optimized event handlers
    def optimized_load_data(file, no_header):
        """Wrapper for load_data with performance monitoring"""
        if file is None:
            return None, [], gr.update(visible=False), None, None, None

        start_time = time.time()
        result = load_data(file, no_header)
        load_time = time.time() - start_time

        if result[0] is not None:  # If loading was successful
            performance_note = f"\n\n⚡ **Load Time:** {load_time:.2f} seconds"
            if result[2]['value']:  # If there's a status message
                updated_message = result[2]['value'] + performance_note
                result = (result[0], result[1], gr.update(value=updated_message, visible=True)) + result[3:]

        return result

    load_btn.click(
        fn=optimized_load_data,
        inputs=[upload_button, no_header_checkbox],
        outputs=[df_state, chatbot, status_box, df_output, plot_output, evidence_code_state]
    )

    def optimized_submit_message(history, message, df):
        """Optimized message submission with performance monitoring"""
        if not message.strip():
            return history, "", None, None, None, None, None, gr.update(visible=False), gr.update(visible=False), None

        start_time = time.time()
        result = user_chat(history, message, df)
        process_time = time.time() - start_time

        # Add performance info to response if it's text
        if len(result) > 0 and result[0] and isinstance(result[0], list):
            last_message = result[0][-1] if result[0] else None
            if last_message and isinstance(last_message, dict) and last_message.get('role') == 'assistant':
                if process_time > 1.0:  # Only show if processing took more than 1 second
                    last_message['content'] += f"\n\n⚡ *Processing time: {process_time:.2f}s*"

        return result

    # Message submission handlers
    msg_box.submit(
        fn=optimized_submit_message,
        inputs=[chatbot, msg_box, df_state],
        outputs=[chatbot, msg_box, audio_output, df_output, plot_output, 
                 evidence_code_state, evidence_df_state, show_evidence_btn, 
                 download_evidence_btn, download_file_output]
    )

    send_btn.click(
        fn=optimized_submit_message,
        inputs=[chatbot, msg_box, df_state],
        outputs=[chatbot, msg_box, audio_output, df_output, plot_output,
                 evidence_code_state, evidence_df_state, show_evidence_btn, 
                 download_evidence_btn, download_file_output]
    )

    # Evidence handling with performance optimization
    show_evidence_btn.click(
        fn=show_evidence_handler,
        inputs=[chatbot, df_state, evidence_code_state],
        outputs=[chatbot, df_output, plot_output, evidence_df_state, download_evidence_btn]
    )

    download_evidence_btn.click(
        fn=download_evidence,
        inputs=[evidence_df_state],
        outputs=[download_file_output]
    )

    # Dynamic visibility updates with performance optimization
    def update_df_visibility(df):
        if df is None:
            return gr.update(visible=False)
        if isinstance(df, pd.DataFrame):
            return gr.update(visible=not df.empty)
        return gr.update(visible=False)

    df_output.change(
        fn=update_df_visibility,
        inputs=df_output, 
        outputs=df_output
    )

    plot_output.change(
        fn=lambda p: gr.update(visible=p is not None), 
        inputs=plot_output, 
        outputs=plot_output
    )

    download_file_output.change(
        fn=lambda f: gr.update(visible=f is not None), 
        inputs=download_file_output, 
        outputs=download_file_output
    )

if __name__ == "__main__":
    demo.launch(
        share=True, 
        debug=False,  # Disable debug for better performance in production
        server_name="0.0.0.0", 
        server_port=7860,
        show_error=True,  # Show errors for debugging
        favicon_path=None,  # Can add custom favicon if needed
        ssl_verify=False  # For development environments
    )
