"""
Simple RAG
"""

from utils import process_documents_folder
from utils.document_search import search_with_llama_answer


def main():
    """Run RAG system with document processing and search"""
    print("🚀 RAG System - Document Processing and Search")
    print("=" * 60)
    
    # Step 1: Process documents from folder
    print("📄 Step 1: Processing documents...")
    collection = process_documents_folder()
    
    if not collection:
        print("❌ No documents processed. Exiting.")
        return
    
    # Step 2: Interactive RAG with Llama
    print("\n🤖 Step 2: Interactive RAG System with Local Llama")
    print("=" * 60)
    print("💡 Ask questions about your documents")
    print("💡 Type 'q' and press Enter to quit")
    print("=" * 60)
    
    # Start infinite loop for questions
    while True:
        # Get user input
        print("\n")
        user_question = input("❓ Your question: ").strip()
        
        # Check if user wants to quit
        if user_question.lower() == 'q':
            print("\n👋 Goodbye! Thanks for using the RAG system!")
            break
        
        # Skip empty questions
        if not user_question:
            print("⚠️  Please enter a question or 'q' to quit")
            continue
        
        # Search and generate answer using Llama
        result = search_with_llama_answer(user_question, n_results=3)
        
        # Show if answer was generated or not
        if result['answer']:
            print("✅ Answer generated using local Llama")
        else:
            print("⚠️  Could not generate answer with Llama")
            print("💡 Make sure Ollama is installed and running")
            print("💡 Install: https://ollama.ai/")
            print("💡 Pull model: ollama pull llama3.2")


if __name__ == "__main__":
    main()