# TCL RAG Q&A Chatbot

## Features

- Multi-file, multi-sheet Excel/CSV Q&A
- Local Integration with Ollama Framework
- EDA and visualization support
- Interactive card UI
- Branded for TCL

## Structure

(Include above project tree and usage instructions)
# 🚀 TCL RAG Q&A Chatbot

An advanced, offline-first data analysis and visualization platform built with Streamlit and powered by local Large Language Models (LLMs) via Ollama.

## ✨ Features

- **Interactive Chat:** Ask natural language questions about your data and get intelligent answers.
- **Local LLM Support:** Runs entirely on your local machine using models like Phi-3, Llama 3, and CodeLlama via Ollama. No API keys needed.
- **File Uploads:** Supports both Excel (`.xlsx`) and CSV (`.csv`) file formats.
- **Modern Tab-Based UI:** A clean, intuitive interface that separates Chat, Data Overview, Advanced Analytics, and History.
- **Comprehensive EDA Suite:**
  - **Basic EDA:** Instantly view data previews, summary statistics, data types, and memory usage.
  - **Advanced EDA:** Interactive tabs for analyzing distributions, correlations, value counts, missing data, outliers, and multivariate relationships (pair plots).
- **Dynamic Visualizations:** The chatbot can generate and execute Python code to create plots based on your questions.
- **Chat History:** Automatically saves your conversation, which you can view, summarize, and export.
- **Performance Optimized:** Uses Streamlit's caching to ensure fast data loading and a responsive UI.

## 📂 Project Structure
tcl_rag_chatbot/
│
├── assets/
│   └── tcl_logo.png
│
├── output/
│   └── responses.json
│
├── techstack/
│   ├── analytics_ui.py
│   ├── card_components.py
│   ├── eda.py
│   ├── file_utils.py
│   ├── llm.py
│   └── prompt.py
│
├── streamlit_app.py
├── requirements.txt
└── README.md


## ⚙️ Setup and Installation

Follow these steps to set up and run the project locally.

### 1. Install Ollama
First, you need to install Ollama on your system. Visit the [Ollama website](https://ollama.com/) and download the installer for your operating system (Windows, macOS, or Linux).

### 2. Pull the Required Models
Once Ollama is running, open your terminal and pull the models you want to use. We recommend starting with the fast and efficient `phi3:mini`.

```bash
ollama pull phi3:mini-4k-instruct-q4_0
ollama pull llama3
ollama pull codellama
3. Set Up the Python Environment
It is highly recommended to use a virtual environment.

Bash

# Create a virtual environment
python -m venv myvenv

# Activate the virtual environment
# On Windows:
myvenv\Scripts\activate
# On macOS/Linux:
source myvenv/bin/activate
4. Install Dependencies
Install all the required Python packages using the requirements.txt file.

Bash

pip install -r requirements.txt
▶️ Running the Application
With your virtual environment activated, run the following command in your terminal from the project's root directory:

Bash

streamlit run streamlit_app.py
Your web browser should open with the application running.
