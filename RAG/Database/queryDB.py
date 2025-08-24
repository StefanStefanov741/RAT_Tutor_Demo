from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

def load_database_from_dir(db_path):
    """
    Loads the vectorstore to a variable by providing the path to the folder containing it.
    
    Args:
    db_path (String): Path to the folder, where the vectorstore was saved.
    
    Returns:
    A reference to the vectorstore found and the specified location.
    """
    try:
        embeddings = OpenAIEmbeddings()
        # Initialize Chroma with the directory where the vector store is persisted
        vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)

        return vectorstore
    except Exception as e:
        print(f"Error loading database: {e}")
        return None

def query_database(query_text, k=5, db_folder="./RAG/Database/Output", min_trust_score=0):
    """
    Queries the ChromaDB database to retrieve the k most similar chunks.
    Also considers metadata such as filename and trust_score.
    """
    db = load_database_from_dir(db_folder)
    if db is None:
        return []
    
    results = db.similarity_search(query_text, k=k)
    
    if not results:
        return []
    
    extracted_data = []
    
    for doc in results:
        metadata = doc.metadata
        trust_score = metadata.get("trust_score", 50)
        filename = metadata.get("filename", "Unknown")
        
        # Only return documents above a certain trust score
        if trust_score >= min_trust_score:
            extracted_data.append({
                "text": doc.page_content,
                "filename": filename,
                "trust_score": trust_score
            })

    # Return the list of dictionaries directly
    return extracted_data
