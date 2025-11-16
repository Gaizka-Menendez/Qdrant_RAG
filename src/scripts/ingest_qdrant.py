from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Document
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client.models import VectorParams, Distance
from src.services.vectorial_db import client
import os
from sentence_transformers import SentenceTransformer
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from qdrant_client import models
# from src.services.embeddings import embeddings_google_genai, embeddings_model_langchain
from src.scripts.text_chunking import semantic_splitter, paragraph_splitter, sliding_window_splitter
import time

embeddings_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-mpnet-base-v2")

# model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
# vector_dim = model.get_sentence_embedding_dimension()
VECTOR_DIM: int = 768

data_path = 'data/optimized_chunks'
loader = SimpleDirectoryReader(data_path)
documents = loader.load_data()

# for doc in documents:
#     source_path = doc.metadata.get('source','')
#     file_name = os.path.basename(source_path)
#     source_name = os.path.splitext(file_name)[0]
#     doc.metadata['source'] = source_name
    
for doc in documents:
    file_path = doc.metadata.get("file_path", "")  # o "file_name"
    file_name = os.path.basename(file_path)
    source_name = os.path.splitext(file_name)[0]   # sin .pdf
    doc.metadata["source"] = source_name
    
collection_name = "alzheimers_disease"

try:
    client.get_collection(collection_name)
    client.delete_collection(collection_name)
except:
    pass 

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=VECTOR_DIM,
        distance=Distance.COSINE),
)

vector_store = QdrantVectorStore(
    client=client, 
    collection_name= collection_name,
    batch_size=1
)

storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex(
    nodes=[],
    storage_context=storage_context,
    embed_model=embeddings_model, # embeddings_model_llama_index o embedding_model_langchain
)


# for document in documents:
#     document.metadata['source'] = document.metadata['file_name'].split('.pd')[0]


for document in documents:
    for i, chunk_text in enumerate(semantic_splitter(document.text)):
        chunk_doc = Document(
            text=chunk_text,
            metadata={
                "source": document.metadata.get("source"),
                "chunk_id": i,
            },
        )
        index.insert(chunk_doc)
    time.sleep(2)