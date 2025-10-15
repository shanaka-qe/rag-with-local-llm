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
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              DOCUMENT PROCESSING PIPELINE                       │
└─────────────────────────────────────────────────────────────────────────────────┘

📄 Documents          🔍 Text Extraction        ✂️ Text Chunking         🧠 Embeddings
(PDF, TXT, MD)   →    (PyMuPDF, LangChain)  →   (500 chars, 100 overlap) →  (mxbai-embed-large-v1)
                                                                              ↓
                                                                         💾 ChromaDB
                                                                      (Vector Storage)
                                                                      (HNSW Indexing)

┌─────────────────────────────────────────────────────────────────────────────────┐
│                              INTERACTIVE RAG PIPELINE                           │
└─────────────────────────────────────────────────────────────────────────────────┘

❓ User Question  →  🔍 Query Embedding  →  🔎 Similarity Search  →  📋 Context Retrieval
                           ↓                        ↑                        ↓
                    (mxbai-embed-large-v1)    (ChromaDB HNSW)        (Top K chunks)
                                                                           ↓
                                                                      🤖 Local LLM
                                                                   (Ollama + Gemma3/Llama3)
                                                                           ↓
                                                                      💬 AI Answer
                                                                  (Generated Response)
```

### **System Architecture Overview**

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           LOCAL RAG SYSTEM ARCHITECTURE                      │
└──────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────┐    ┌─────────────────────┐    ┌─────────────────────┐
│   📁 DOCUMENT       │    │   🤖 LLM            │    │   💬 INTERACTIVE    │
│   PROCESSING        │    │   MANAGEMENT        │    │   RAG               │
├─────────────────────┤    ├─────────────────────┤    ├─────────────────────┤
│                     │    │                     │    │                     │
│ Documents           │    │ Ollama              │    │ User Question       │
│     ↓               │    │     ↓               │    │     ↓               │
│ LangChain Loaders   │    │ Model Detection     │    │ Search              │
│     ↓               │    │     ↓               │    │     ↓               │
│ Text Chunking       │    │ Gemma3/Llama3       │    │ Context             │
│     ↓               │    │                     │    │     ↓               │
│ Embeddings          │    │                     │    │ LLM                 │
│     ↓               │    │                     │    │     ↓               │
│ ChromaDB            │    │                     │    │ Answer              │
│                     │    │                     │    │                     │
└─────────────────────┘    └─────────────────────┘    └─────────────────────┘
         │                           │                           ↑
         └───────────────────────────┼───────────────────────────┘
                                     │
                             ┌────────────────────┐
                             │   🔄 DATA FLOW     │
                             │                    │
                             │ ChromaDB  ←──────  │
                             │     ↓              │
                             │ Similarity Search  │
                             │     ↓              │
                             │ Context Retrieval  │
                             └────────────────────┘
```

### **Complete RAG Flow Diagram**

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              COMPLETE RAG WORKFLOW                              │
└─────────────────────────────────────────────────────────────────────────────────┘

SETUP PHASE:
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   📄 Docs   │───▶│   🔍 Text   │───▶│   ✂️ Chunks │───▶│   🧠 Embed  │
│ (PDF/TXT/MD)│    │ Extraction  │    │ (500 chars) │    │ (1024 dims) │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                                                              │
                                                              ▼
                                                    ┌─────────────┐
                                                    │   💾 Store  │
                                                    │  ChromaDB   │
                                                    └─────────────┘

QUERY PHASE:
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   ❓ Query  │───▶│   🔍 Embed  │───▶│   🔎 Search │───▶│   📋 Context│
│ (User Q&A)  │    │   Query     │    │ Similarity  │    │ Retrieval   │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                                                              │
                                                              ▼
                                                    ┌─────────────┐
                                                    │   🤖 LLM    │
                                                    │ Generation  │
                                                    └─────────────┘
                                                              │
                                                              ▼
                                                    ┌─────────────┐
                                                    │   💬 Answer │
                                                    │ (AI Response)│
                                                    └─────────────┘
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

**For detailed setup instructions, see [USER_GUIDE.md](USER_GUIDE.md)**

```bash
# 1. Install Ollama and pull a model
brew install ollama
ollama pull gemma3:4b

# 2. Install dependencies
git clone <your-repo-url>
cd rag-with-local-llm
uv sync

# 3. Add your documents and run
cp your-documents.pdf data/documents/
python main.py
```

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
