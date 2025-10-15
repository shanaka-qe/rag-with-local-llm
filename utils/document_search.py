"""
Search utilities for RAG system with local Llama integration
"""

import sys
from pathlib import Path
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import settings
from utils.llm_manager import create_llm


def search_with_llama_answer(query: str, n_results: int = 3, model_name: str = None):
    """
    Search documents and generate answer using local Llama model
    
    Args:
        query: User's question
        n_results: Number of search results to retrieve
        model_name: Ollama model name to use
        
    Returns:
        Dictionary with search results and LLM-generated answer
    """
    
    # Step 1: Connect to ChromaDB
    client = chromadb.PersistentClient(path="./data/chroma_db")
    collection = client.get_collection("documents")
    
    # Step 2: Create embedding model
    embeddings_model = HuggingFaceEmbeddings(
        model_name=settings.get_embedding_model(),
        model_kwargs={"device": settings.EMBEDDING_DEVICE}
    )
    
    # Step 3: Convert query to embedding
    formatted_query = settings.format_query(query)
    query_embedding = embeddings_model.embed_query(formatted_query)
    
    # Step 4: Search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    
    # Step 5: Combine search results into context
    context_docs = results['documents'][0]
    context = "\n\n".join(context_docs)
    
    # Step 6: Generate answer using local Llama
    print(f"\n🤖 Generating answer using local Llama...")
    
    try:
        # Create LLM instance
        llm = create_llm(model_name=model_name)
        
        # Check if LLM is available
        if not llm.is_available():
            print("⚠️  Local Llama not available. Showing search results only.")
            return {
                'search_results': results,
                'answer': None,
                'context': context
            }
        
        # Generate answer
        answer = llm.generate_answer(context, query)
        
        print(f"\n💡 Answer:")
        print(f"{answer}")
        
        return {
            'search_results': results,
            'answer': answer,
            'context': context
        }
        
    except Exception as e:
        print(f"❌ Error using local Llama: {e}")
        print("📋 Showing search results only:")
        return {
            'search_results': results,
            'answer': None,
            'context': context
        }
