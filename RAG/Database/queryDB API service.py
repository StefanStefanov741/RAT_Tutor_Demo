import requests
import json
import os
from RAG.Database.config import CHROMA_API_IP

def query_database(query_text, k=5, min_trust_score=0):
    """
    Queries the external ChromaDB service to retrieve the k most similar chunks.
    Also considers metadata such as filename and trust_score.
    """
    # Get the API IP from config file
    api_ip = CHROMA_API_IP
    api_url = f"http://{api_ip}:5000/query"
    
    # Prepare the payload
    payload = {
        "query": query_text,
        "k": k,
        "min_trust": min_trust_score,
    }
    
    try:
        # Make the request to the external service
        response = requests.post(api_url, json=payload)
        response.raise_for_status()  # Raise exception for HTTP errors
        
        # Return the JSON response directly
        return response.json()
    except Exception as e:
        print(f"Error querying database: {e}")
        return []
