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

## 📁 Project Structure

```
rag-with-local-llm/
├── config/
│   └── settings.py              # Configuration settings
├── utils/
│   ├── document_processor.py   # Document processing
│   ├── document_search.py       # Search with Llama
│   └── llm_manager.py          # Llama model management
├── data/
│   ├── documents/               # Your documents go here
│   └── chroma_db/              # ChromaDB storage (auto-created)
├── main.py                     # Interactive RAG system
├── check_models.py             # Check available Llama models
└── pyproject.toml             # Dependencies
```

## 🚀 Quick Start

### 1. Install Ollama
```bash
# macOS
brew install ollama

# Or download from: https://ollama.ai/
```

### 2. Pull a Llama Model
```bash
# Pull a model (choose one)
ollama pull llama3.2        # Small, fast
ollama pull llama3.1         # Larger, better quality
ollama pull llama3:latest    # Latest version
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
3. **Get answers**: The system searches your documents and generates answers using Llama
4. **Quit**: Type 'q' and press Enter

### Example Session
```
❓ Your question: What is the main topic of the document?
🔍 Searching for: What is the main topic of the document?

🤖 Generating answer using local Llama...
🤖 Auto-detected model: llama3:latest

💡 Answer:
Based on the document content, the main topic appears to be...

❓ Your question: q
👋 Goodbye! Thanks for using the RAG system!
```

## 🔧 Configuration

### Check Available Models
```bash
python check_models.py
```

### Customize Llama Model
Edit `utils/llm_manager.py` to change model preferences:
```python
# Preferred models in order (best to worst)
preferred_models = [
    'llama3.2',
    'llama3.1', 
    'llama3:latest',
    'llama2:latest',
    # ... your models
]
```

## 🧠 How It Works

### 1. Document Processing
- **Load documents** from `data/documents/` folder
- **Extract text** from PDFs, TXT, and MD files
- **Split into chunks** for better processing
- **Create embeddings** using mxbai-embed-large-v1
- **Store in ChromaDB** for fast retrieval

### 2. Interactive RAG
- **User asks question** in the console
- **Search documents** using semantic similarity
- **Retrieve relevant chunks** from your documents
- **Generate answer** using your local Llama model
- **Display answer** to the user

### 3. Complete Pipeline
```
Documents → Chunks → Embeddings → ChromaDB → Search → Llama → Answer
```

## 🛠️ Troubleshooting

### "No Ollama models found"
```bash
# Check if Ollama is running
ollama list

# Install a model
ollama pull llama3.2
```

### "Could not connect to Ollama"
```bash
# Start Ollama service
ollama serve

# Or restart Ollama
```

### Model not detected
```bash
# Check available models
python check_models.py

# The system will show which model it auto-selected
```

## 📊 Supported Models

The system automatically detects and uses:
- **llama3.2** (recommended for speed)
- **llama3.1** (better quality)
- **llama3:latest** (latest version)
- **llama2:latest** (fallback)
- **gemma3**, **qwen3**, **deepseek-coder** (if available)

## 🔧 Dependencies

- **ollama**: Local Llama model management
- **langchain**: RAG framework
- **chromadb**: Vector database
- **sentence-transformers**: Embedding models
- **transformers**: Hugging Face models

## 🚀 Next Steps

1. **Add more documents** to `data/documents/`
2. **Try different Llama models** for better answers
3. **Customize the prompt** in `utils/llm_manager.py`
4. **Build a web interface** for easier use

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
- **Meta** for Llama models