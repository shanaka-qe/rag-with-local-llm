"""
Utils package for RAG system
"""

from .document_processor import (
    process_documents_folder,
    clear_chroma_db,
    load_documents_from_folder
)

# Document search is available via direct import if needed
# from .document_search import search_with_llama_answer

__all__ = [
    "process_documents_folder",
    "clear_chroma_db",
    "load_documents_from_folder"
]
