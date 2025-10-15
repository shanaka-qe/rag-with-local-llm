# Local RAG Solution with Llama

**Author:** Shanaka Fernando  
**LinkedIn:** https://www.linkedin.com/in/shanaka-qe/

A complete local Retrieval-Augmented Generation (RAG) system with **local Llama integration**. Ask questions about your documents and get intelligent answers powered by your own Llama models - no API keys or internet required!

## 🚀 Features

- **🤖 Local Llama Integration**: Uses your own Llama models via Ollama
- **📄 Document Processing**: Supports PDF, TXT, and Markdown files
- **🔍 Smart Search**: Semantic search with similarity scoring
- **💬 Interactive Q&A**: Ask questions and get AI-generated answers
- **🏠 Completely Local**: No API keys, no internet required
- **⚡ Auto-Detection**: Automatically finds your best available Llama model
- **🔧 Simple Setup**: Just install Ollama and run!

## 🛠️ Technical Architecture

### **Core Technologies**
- **LangChain**: RAG framework for document processing and retrieval
- **Ollama**: Local LLM management and inference
- **ChromaDB**: Vector database for semantic search
- **mxbai-embed-large-v1**: High-quality embeddings (1024 dimensions)
- **PyMuPDF**: PDF text extraction
- **Transformers**: Hugging Face model integration

### **RAG Pipeline Architecture**
```
Documents → Text Extraction → Chunking → Embeddings → ChromaDB → Search → Context → Llama → Answer
```

### **Model Priority System**
The system automatically selects the best available model in this order:
1. **gemma3** (Google's powerful model)
2. **llama3:latest** (Meta's latest Llama)
3. **llama2:latest** (Meta's Llama 2)
4. **qwen3** (Alibaba's model)
5. **deepseek-coder** (Specialized coding model)
6. **phi** (Microsoft's model)

## 📁 Project Structure

```
rag-with-local-llm/
├── config/
│   └── settings.py              # Configuration settings
├── utils/
│   ├── document_processor.py   # Document processing with LangChain
│   ├── document_search.py       # Search with Llama integration
│   └── llm_manager.py          # Ollama model management
├── data/
│   ├── documents/               # Your documents go here
│   └── chroma_db/              # ChromaDB storage (auto-created)
├── main.py                     # Interactive RAG system
└── pyproject.toml             # Dependencies
```

## 🚀 Quick Start

### 1. Install Ollama
```bash
# macOS
brew install ollama

# Or download from: https://ollama.ai/
```

### 2. Pull a Model
```bash
# Pull a model (choose one)
ollama pull gemma3:4b         # Google's powerful model (recommended)
ollama pull llama3.2          # Meta's Llama 3.2 (fast)
ollama pull llama3.1          # Meta's Llama 3.1 (better quality)
```

### 3. Install Dependencies
```bash
# Clone and install
git clone <your-repo-url>
cd rag-with-local-llm
uv sync
```

### 4. Add Your Documents
```bash
# Add your documents to data/documents/
cp your-document.pdf data/documents/
cp your-notes.txt data/documents/
```

### 5. Run the System
```bash
# Start the interactive RAG system
python main.py
```

## 💬 How to Use

1. **Run the system**: `python main.py`
2. **Ask questions**: Type your question and press Enter
3. **Get answers**: The system searches your documents and generates answers using your local model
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
Based on the document content, the main topic appears to be...

❓ Your question: q
👋 Goodbye! Thanks for using the RAG system!
```

## 🔧 Technical Configuration

### **Embedding Model**
- **Model**: `mixedbread-ai/mxbai-embed-large-v1`
- **Dimensions**: 1024
- **Device**: CPU (configurable to CUDA)
- **Purpose**: Converts text to high-quality vectors for semantic search

### **Document Processing**
- **Chunk Size**: 500 characters (configurable)
- **Chunk Overlap**: 100 characters (configurable)
- **Supported Formats**: PDF, TXT, Markdown
- **Text Extraction**: PyMuPDF for PDFs, built-in for text files

### **Vector Database**
- **Database**: ChromaDB
- **Storage**: Local SQLite + binary files
- **Indexing**: HNSW for fast similarity search
- **Persistence**: Automatic local storage

### **LLM Integration**
- **Framework**: Ollama for local model management
- **Model Selection**: Automatic priority-based selection
- **Temperature**: 0.7 (configurable)
- **Max Tokens**: 512 (configurable)
- **Context Window**: Uses retrieved document chunks

## 🧠 How It Works

### **1. Document Processing Pipeline**
```
PDF/TXT/MD → Text Extraction → Chunking → Embeddings → ChromaDB Storage
```

### **2. Interactive RAG Pipeline**
```
User Question → Embedding → Similarity Search → Context Retrieval → Llama Generation → Answer
```

### **3. Technical Flow**
1. **Document Loading**: LangChain loaders extract text from various formats
2. **Text Chunking**: CharacterTextSplitter creates overlapping chunks
3. **Embedding Creation**: mxbai-embed-large-v1 converts text to vectors
4. **Vector Storage**: ChromaDB stores embeddings with metadata
5. **Query Processing**: User questions converted to embeddings
6. **Similarity Search**: ChromaDB finds most relevant chunks
7. **Context Assembly**: Retrieved chunks combined into context
8. **LLM Generation**: Ollama generates answer from context
9. **Response Delivery**: Formatted answer returned to user

## 🔧 Configuration Options

### **Model Priority Customization**
Edit `utils/llm_manager.py` to change model preferences:
```python
preferred_models = [
    'gemma3',              # Google's powerful model
    'llama3:latest',       # Meta's latest
    'llama2:latest',       # Meta's Llama 2
    'qwen3',               # Alibaba's model
    'deepseek-coder',      # Coding specialist
    'phi'                  # Microsoft's model
]
```

### **Processing Settings**
Edit `config/settings.py`:
```python
# Document processing
CHUNK_SIZE = 500          # Characters per chunk
CHUNK_OVERLAP = 100       # Overlap between chunks

# Embedding model
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
EMBEDDING_DEVICE = "cpu"  # Change to "cuda" if you have GPU
```

## 🛠️ Troubleshooting

### **"No Ollama models found"**
```bash
# Check if Ollama is running
ollama list

# Install a model
ollama pull gemma3:4b
```

### **"Could not connect to Ollama"**
```bash
# Start Ollama service
ollama serve
```

### **Model not detected**
```bash
# Check available models
ollama list

# The system will show which model it auto-selected
```

## 📊 Performance Characteristics

### **Embedding Performance**
- **Model**: mxbai-embed-large-v1 (1024 dimensions)
- **Speed**: ~100-200 docs/second on CPU
- **Quality**: High-quality semantic representations
- **Memory**: ~2GB RAM for embedding model

### **Search Performance**
- **Database**: ChromaDB with HNSW indexing
- **Speed**: Sub-second retrieval for typical document sets
- **Scalability**: Handles thousands of documents efficiently
- **Storage**: ~1MB per 1000 document chunks

### **LLM Performance**
- **Gemma3:4b**: ~2-5 seconds per answer (CPU)
- **Llama3.2**: ~3-8 seconds per answer (CPU)
- **Llama3.1**: ~5-15 seconds per answer (CPU)
- **GPU Acceleration**: 3-5x faster with CUDA

## 🔧 Dependencies

### **Core Framework**
- **langchain**: RAG framework and document processing
- **ollama**: Local LLM management and inference
- **chromadb**: Vector database for semantic search

### **Embedding & Models**
- **sentence-transformers**: Embedding model framework
- **transformers**: Hugging Face model integration
- **torch**: PyTorch backend for models

### **Document Processing**
- **pymupdf**: PDF text extraction
- **pypdf**: Alternative PDF processing
- **python-dotenv**: Environment configuration

### **Utilities**
- **numpy**: Numerical operations
- **tqdm**: Progress bars
- **pathlib**: File system operations

## 🚀 Next Steps

1. **Add more documents** to `data/documents/`
2. **Try different models** for better answers
3. **Customize the prompt** in `utils/llm_manager.py`
4. **Build a web interface** for easier use
5. **Scale to large document collections**

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test with your documents
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **Ollama** for local Llama model management
- **LangChain** for the RAG framework
- **ChromaDB** for vector storage
- **Hugging Face** for embedding models
- **Mixedbread AI** for mxbai embeddings
- **Meta** for Llama models
- **Google** for Gemma models