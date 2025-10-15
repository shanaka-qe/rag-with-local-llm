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


def search_with_llama_answer(query: str, n_results: int = 3, model_name: str = None, prompt_style: str = "default"):
    """
    Search documents and generate answer using local Llama model
    
    Args:
        query: User's question
        n_results: Number of search results to retrieve
        model_name: Ollama model name to use
        prompt_style: Style of prompt to use (default, formal, conversational, technical)
        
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
    
    # Step 5: Rank and filter context using improved algorithm
    context = rank_and_filter_context(results, query, max_context_length=2000)
    
    # Step 6: Generate answer using local Llama with specified prompt style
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
        
        # Generate answer with specified prompt style
        answer = llm.generate_answer(context, query, prompt_style=prompt_style)
        
        print(f"\n💡 Answer ({prompt_style} style):")
        print(f"{answer}")
        
        return {
            'search_results': results,
            'answer': answer,
            'context': context,
            'prompt_style': prompt_style
        }
        
    except Exception as e:
        print(f"❌ Error using local Llama: {e}")
        print("📋 Showing search results only:")
        return {
            'search_results': results,
            'answer': None,
            'context': context
        }

# Smart ranking and filtering 
def rank_and_filter_context(search_results, query: str, max_context_length: int = 2000):
    """
    Rank results by relevance and filter for quality
    
    Args:
        search_results: Results from ChromaDB query
        query: Original user question
        max_context_length: Maximum context length for LLM
        
    Returns:
        Filtered and ranked context string
    """
    # Get documents and their similarity scores
    documents = search_results['documents'][0]
    distances = search_results['distances'][0]
    
    # Score each result based on multiple factors
    scored_results = []
    
    for i, (doc, distance) in enumerate(zip(documents, distances)):
        # Calculate relevance score (higher is better)
        relevance_score = calculate_relevance_score(doc, query, distance)
        scored_results.append((doc, relevance_score))
    
    # Sort by relevance score (highest first)
    scored_results.sort(key=lambda x: x[1], reverse=True)
    
    # Filter out low-quality results (score < 0.3)
    filtered_results = [(doc, score) for doc, score in scored_results if score > 0.3]
    
    # Build context with length limit
    context_parts = []
    current_length = 0
    
    for doc, score in filtered_results:
        if current_length + len(doc) < max_context_length:
            context_parts.append(doc)
            current_length += len(doc)
        else:
            break  # Stop if we'd exceed the limit
    
    return "\n\n".join(context_parts)

def calculate_relevance_score(document: str, query: str, distance: float):
    """
    Calculate relevance score based on multiple factors
    
    Args:
        document: Retrieved document chunk
        query: User's question
        distance: Similarity distance from ChromaDB
        
    Returns:
        Relevance score (0-1, higher is better)
    """
    # Distance score (lower distance = higher score)
    distance_score = 1 - distance
    
    # Keyword overlap score
    query_words = set(query.lower().split())
    doc_words = set(document.lower().split())
    keyword_overlap = len(query_words.intersection(doc_words))
    keyword_score = keyword_overlap / len(query_words) if query_words else 0
    
    # Document length score (prefer medium-length docs, not too short or too long)
    doc_length = len(document)
    if 200 <= doc_length <= 1000:  # Sweet spot for chunk length
        length_score = 1.0
    elif doc_length < 200:
        length_score = doc_length / 200  # Shorter docs get lower score
    else:
        length_score = max(0.5, 1000 / doc_length)  # Very long docs get lower score
    
    # Combined score with weights
    total_score = (
        distance_score * 0.4 +      # 40% weight to semantic similarity
        keyword_score * 0.4 +       # 40% weight to keyword overlap
        length_score * 0.2          # 20% weight to document length
    )
    
    return total_score