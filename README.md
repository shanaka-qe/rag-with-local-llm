# Local RAG Solution with Llama

**Author:** Shanaka Fernando  
**LinkedIn:** https://www.linkedin.com/in/shanaka-qe/

A complete local Retrieval-Augmented Generation (RAG) system with **local Llama integration**. Ask questions about your documents and get intelligent answers powered by your own Llama models - no API keys or internet required!

## 🚀 Features

- **🤖 Local Llama Integration**: Uses your own Llama models via Ollama
- **📄 Document Processing**: Supports PDF, TXT, and Markdown files with intelligent chunking
- **🔍 Smart Search**: Advanced semantic search with multi-factor relevance ranking
- **🎯 Improved Retrieval**: Context ranking and filtering for better answer quality
- **💬 Interactive Q&A**: Ask questions and get AI-generated answers
- **🎨 Flexible Prompts**: Multiple response styles (default, formal, conversational, technical)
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

📄 Documents          🔍 Text Extraction        ✂️ Smart Chunking         🧠 Embeddings
(PDF, TXT, MD)   →    (PyMuPDF, LangChain)  →   (800 chars, 150 overlap) →  (mxbai-embed-large-v1)
                                                 (Recursive splitting)
                                                                              ↓
                                                                         💾 ChromaDB
                                                                      (Vector Storage)
                                                                      (HNSW Indexing)

┌─────────────────────────────────────────────────────────────────────────────────┐
│                              INTERACTIVE RAG PIPELINE                           │
└─────────────────────────────────────────────────────────────────────────────────┘

❓ User Question  →  🔍 Query Embedding  →  🔎 Similarity Search  →  📊 Smart Ranking
                           ↓                        ↑                        ↓
                    (mxbai-embed-large-v1)    (ChromaDB HNSW)        (Multi-factor scoring)
                                                                           ↓
                                                                    📋 Context Filtering
                                                                    (Quality threshold)
                                                                           ↓
                                                                      🎨 Prompt Template
                                                                   (Style selection)
                                                                           ↓
                                                                      🤖 Local LLM
                                                                   (Ollama + Gemma3/Llama3)
                                                                           ↓
                                                                      💬 AI Answer
                                                                  (Clean, direct response)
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
│   ├── document_processor.py   # Document processing with smart chunking
│   ├── document_search.py       # Advanced search with ranking & filtering
│   ├── llm_manager.py          # Ollama model management
│   └── prompt_templates.py     # Flexible prompt templates (4 styles)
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
2. **Smart Chunking**: RecursiveCharacterTextSplitter creates semantic chunks (800 chars, 150 overlap)
3. **Embedding Creation**: mxbai-embed-large-v1 converts text to vectors (1024 dimensions)
4. **Vector Storage**: ChromaDB stores embeddings with HNSW indexing
5. **Query Processing**: User questions converted to embeddings with query formatting
6. **Similarity Search**: ChromaDB finds candidate chunks using cosine similarity
7. **Multi-Factor Ranking**: Chunks scored by semantic similarity + keyword overlap + length quality
8. **Context Filtering**: Low-quality results removed (threshold: 0.3), length limited (2000 chars)
9. **Prompt Template**: Context formatted with selected style (default/formal/conversational/technical)
10. **LLM Generation**: Ollama generates clean, direct answer from context
11. **Response Cleanup**: Remove conversational starters for professional output

## ✨ Advanced Features & Improvements

### **Smart Chunking Strategy**
- **RecursiveCharacterTextSplitter**: Respects semantic boundaries (paragraphs, sentences)
- **Larger chunks**: 800 characters (vs 500) for better context preservation
- **Better overlap**: 150 characters (vs 100) to avoid information loss
- **Separators**: `["\n\n", "\n", ". ", "! ", "? ", " ", ""]` for natural text boundaries

### **Multi-Factor Context Ranking**
Retrieved chunks are scored using three factors:
1. **Semantic Similarity (40%)**: Vector distance from query
2. **Keyword Overlap (40%)**: Query terms present in chunk
3. **Document Length (20%)**: Preference for medium-length chunks (200-1000 chars)

### **Context Quality Filtering**
- **Relevance threshold**: Filters out chunks with score < 0.3
- **Length management**: Maximum 2000 characters for LLM context
- **Smart selection**: Only includes highest-quality, most relevant chunks

### **Flexible Prompt Templates**
Four built-in response styles in `utils/prompt_templates.py`:

1. **Default**: Professional, direct answers without conversational starters
2. **Formal**: Authoritative, structured responses for research
3. **Conversational**: Friendly, natural language (allows some informality)
4. **Technical**: Precise, detailed technical documentation style

Each template includes:
- Explicit instructions with examples
- Clear rules about response format
- Good vs Bad examples for the LLM

### **Response Quality Controls**
- **Prompt engineering**: Strong instructions to avoid conversational starters
- **Post-processing**: Safety net to remove "Okay", "Well", "So", etc.
- **Professional output**: Clean, direct responses that start immediately with information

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
2. **Try different models** (gemma3:12b, llama3, etc.) for better answers
3. **Experiment with prompt styles** - try formal, conversational, or technical templates
4. **Customize prompt templates** in `utils/prompt_templates.py` for your use case
5. **Adjust ranking weights** in `document_search.py` to tune retrieval quality
6. **Build a web interface** for easier use (Streamlit, Gradio, or FastAPI)
7. **Scale to large document collections** with batch processing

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
