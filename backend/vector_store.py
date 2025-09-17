# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain.vectorstores import FAISS

# def get_vector_store(text_chunks, folder="faiss_index"):
#     embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
#     store = FAISS.from_texts(text_chunks, embedding=embeddings)
#     store.save_local(folder)

# def load_vector_store(folder="faiss_index"):
#     embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
#     return FAISS.load_local(folder, embeddings, allow_dangerous_deserialization=True)

# from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings

# def get_vector_store(text_chunks, folder="faiss_index"):
#     # Use HuggingFace sentence-transformers (runs locally, no quota issues)
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#     store = FAISS.from_texts(text_chunks, embedding=embeddings)
#     store.save_local(folder)

# def load_vector_store(folder="faiss_index"):
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#     return FAISS.load_local(folder, embeddings, allow_dangerous_deserialization=True)


import os
import shutil
from huggingface_hub import snapshot_download
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def ensure_model_available(model_id="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Ensure the Hugging Face model is available and not corrupted.
    If corrupted, delete cache and re-download.
    """
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    model_dir = os.path.join(cache_dir, f"models--{model_id.replace('/', '--')}")

    try:
        # Try a dry-run load by forcing metadata fetch
        snapshot_download(model_id, local_files_only=True)
        print(f"✅ Model {model_id} already available and healthy.")
    except Exception as e:
        print(f"⚠️ Model cache might be corrupted: {e}")
        if os.path.exists(model_dir):
            print(f"🗑️ Deleting corrupted model cache: {model_dir}")
            shutil.rmtree(model_dir)
        print(f"⬇️ Re-downloading model {model_id} ...")
        snapshot_download(model_id, force_download=True)
        print("✅ Model downloaded successfully!")

def get_vector_store(text_chunks, folder="faiss_index"):
    """
    Create a FAISS vector store from text chunks using HuggingFace embeddings.
    """
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    ensure_model_available(model_id)

    embeddings = HuggingFaceEmbeddings(model_name=model_id)
    store = FAISS.from_texts(text_chunks, embedding=embeddings)
    store.save_local(folder)
    print(f"✅ Vector store saved to {folder}")
    return store

def load_vector_store(folder="faiss_index"):
    """
    Load FAISS vector store from local storage.
    """
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    ensure_model_available(model_id)

    embeddings = HuggingFaceEmbeddings(model_name=model_id)
    store = FAISS.load_local(folder, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ Vector store loaded from {folder}")
    return store
