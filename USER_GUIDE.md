# User Guide - Local RAG with Llama

This guide will walk you through setting up and using the Local RAG Solution with Llama integration.

## 📋 Prerequisites

Before you begin, ensure you have:

- **Python 3.13+** installed on your system
- **uv package manager** installed
- **Ollama** installed for local Llama models
- **Git** for cloning the repository

### Installing uv (if not already installed)

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Installing Ollama

```bash
# macOS
brew install ollama

# Or download from: https://ollama.ai/
```

## 🚀 Quick Start

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd rag-with-local-llm
```

### Step 2: Install Dependencies

```bash
# Install all required packages
uv sync
```

### Step 3: Install a Model

```bash
# Pull a model (choose one)
ollama pull gemma3:4b         # Google's powerful model (recommended)
ollama pull llama3.2          # Meta's Llama 3.2 (fast)
ollama pull llama3.1          # Meta's Llama 3.1 (better quality)
ollama pull llama3:latest     # Latest version
```

### Step 4: Prepare Your Documents

1. **Navigate to the documents folder:**
   ```bash
   cd data/documents
   ```

2. **Remove sample files (optional):**
   ```bash
   rm sample-*
   ```

3. **Add your own documents:**
   - Copy your PDF, TXT, or MD files to `data/documents/`
   - Supported formats: `.pdf`, `.txt`, `.md`

### Step 5: Run the Interactive RAG System

```bash
# Start the interactive system
python main.py
```

**What happens:**
- Documents are automatically processed
- Embeddings are created and stored
- Interactive Q&A session starts
- Ask questions and get AI-generated answers!

## 💬 Using the Interactive System

### Basic Usage

1. **Start the system**: `python main.py`
2. **Ask questions**: Type your question and press Enter
3. **Get answers**: The system searches your documents and generates answers
4. **Quit**: Type 'q' and press Enter

### Example Session

```
🚀 RAG System - Document Processing and Search
============================================================
📄 Step 1: Processing documents...
✅ Documents processed successfully!

🤖 Step 2: Interactive RAG System with Local Llama
============================================================
💡 Ask questions about your documents
💡 Type 'q' and press Enter to quit
============================================================

❓ Your question: What is the main topic?
🔍 Searching for: What is the main topic?

🤖 Generating answer using local Llama...
🤖 Auto-detected model: gemma3:4b

💡 Answer:
Based on the document content, the main topic appears to be quantum computing research...

❓ Your question: Who is the author?
🔍 Searching for: Who is the author?

🤖 Generating answer using local Llama...

💡 Answer:
The author appears to be Prof. Elena Rodriguez, who is the Research Director...

❓ Your question: q
👋 Goodbye! Thanks for using the RAG system!
```

## 🔧 Configuration

### Check Available Models

```bash
# See which Llama models you have
python check_models.py
```

### Customize Model Selection

Edit `utils/llm_manager.py` to change model preferences:

```python
# Preferred models in order (best to worst)
preferred_models = [
    'gemma3',              # Google's powerful model (first priority)
    'llama3:latest',       # Meta's latest Llama
    'llama2:latest',       # Meta's Llama 2
    'qwen3',               # Alibaba's model
    'deepseek-coder',      # Coding specialist
    'phi'                  # Microsoft's model
]
```

### Advanced Settings

Edit `config/settings.py` to customize:

```python
# Document processing
CHUNK_SIZE = 500          # Characters per chunk
CHUNK_OVERLAP = 100       # Overlap between chunks

# Embedding model
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
EMBEDDING_DEVICE = "cpu"  # Change to "cuda" if you have GPU

# LLM settings (for future use)
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 512
```

### Technical Configuration Details

#### **Embedding Model**
- **Model**: `mixedbread-ai/mxbai-embed-large-v1`
- **Dimensions**: 1024
- **Device**: CPU (configurable to CUDA)
- **Purpose**: Converts text to high-quality vectors for semantic search

#### **Document Processing**
- **Chunk Size**: 500 characters (configurable)
- **Chunk Overlap**: 100 characters (configurable)
- **Supported Formats**: PDF, TXT, Markdown
- **Text Extraction**: PyMuPDF for PDFs, built-in for text files

#### **Vector Database**
- **Database**: ChromaDB
- **Storage**: Local SQLite + binary files
- **Indexing**: HNSW for fast similarity search
- **Persistence**: Automatic local storage

#### **LLM Integration**
- **Framework**: Ollama for local model management
- **Model Selection**: Automatic priority-based selection
- **Temperature**: 0.7 (configurable)
- **Max Tokens**: 512 (configurable)
- **Context Window**: Uses retrieved document chunks

## 📚 Programmatic Usage

### Basic Document Processing

```python
from utils import process_documents_folder

# Process documents from data/documents folder
collection = process_documents_folder()
```

### Search with Llama

```python
from utils.document_search import search_with_llama_answer

# Ask a question and get an AI-generated answer
result = search_with_llama_answer("What is machine learning?", n_results=3)

# The result contains the answer and search results
print(result['answer'])    # AI-generated answer
print(result['context'])   # Retrieved context
print(result['search_results'])  # Raw search results
```

### Check Available Models

```python
from utils.llm_manager import show_available_models, get_best_available_model

# Show all available models
show_available_models()

# Get the best available model
best_model = get_best_available_model()
print(f"Best model: {best_model}")
```

## 🐛 Troubleshooting

### Common Issues

#### 1. "No Ollama models found"
```bash
# Check if Ollama is running
ollama list

# If no models, install one
ollama pull llama3.2
```

#### 2. "Could not connect to Ollama"
```bash
# Start Ollama service
ollama serve

# Or restart Ollama completely
```

#### 3. "Local Llama not available"
```bash
# Check if Ollama is running
ollama list

# Test a simple generation
ollama run llama3.2 "Hello"
```

#### 4. Model not detected
```bash
# Check which models are available
python check_models.py

# The system will show which model it auto-selected
```

#### 5. Import Errors
```
ModuleNotFoundError: No module named 'config'
```
**Solution:** Make sure you're running from the project root directory.

#### 6. ChromaDB Issues
```bash
# Clear the database and reprocess
rm -rf data/chroma_db/
python main.py
```

### Performance Tips

1. **For faster responses**: Use `llama3.2` (smaller model)
2. **For better quality**: Use `llama3.1` or `llama3:latest`
3. **For GPU acceleration**: Set `EMBEDDING_DEVICE = "cuda"` in settings
4. **For large documents**: Increase `CHUNK_SIZE` to 1000
5. **For better search**: Decrease `CHUNK_SIZE` to 300

## 📊 Understanding the Output

### System Startup
```
🚀 RAG System - Document Processing and Search
============================================================
📄 Step 1: Processing documents...
✅ Documents processed successfully!

🤖 Step 2: Interactive RAG System with Local Llama
============================================================
💡 Ask questions about your documents
💡 Type 'q' and press Enter to quit
============================================================
```

### Question Processing
```
❓ Your question: What is the main topic?
🔍 Searching for: What is the main topic?

🤖 Generating answer using local Llama...
🤖 Auto-detected model: gemma3:4b

💡 Answer:
Based on the document content, the main topic appears to be...
```

### Error Messages
```
⚠️  Local Llama not available. Showing search results only.
💡 Make sure Ollama is installed and running
💡 Install: https://ollama.ai/
💡 Pull model: ollama pull llama3.2
```

## 🔄 Workflow

### Typical Workflow

1. **Add documents** to `data/documents/`
2. **Run the system** with `python main.py`
3. **Ask questions** in the interactive session
4. **Get AI-generated answers** from your documents
5. **Quit** when done

### Development Workflow

1. **Make changes** to your documents
2. **Restart the system** - it will reprocess automatically
3. **Test with questions** to verify changes
4. **Adjust settings** in `config/settings.py` if needed

## 🚀 Next Steps

After setting up the basic system:

1. **Add more documents** to expand your knowledge base
2. **Try different Llama models** for better answers
3. **Customize the prompt** in `utils/llm_manager.py`
4. **Build a web interface** for easier use
5. **Scale to large document collections**

## 📞 Support

If you encounter issues:

1. Check the troubleshooting section above
2. Run `python check_models.py` to verify your setup
3. Ensure Ollama is running: `ollama list`
4. Verify your document formats are supported
5. Check the error messages carefully

## 📝 Notes

- **First run:** May take longer due to model downloads
- **Subsequent runs:** Much faster with cached models
- **Storage:** ChromaDB files are stored in `data/chroma_db/`
- **Documents:** Keep your source documents in `data/documents/`
- **Models:** Ollama models are stored in your Ollama directory
- **Privacy:** Everything runs locally - no data leaves your machine