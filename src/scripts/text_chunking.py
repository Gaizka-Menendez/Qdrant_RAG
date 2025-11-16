from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.schema import MetadataMode
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
# Alternativa modelo: model_name="sentence-transformers/all-MiniLM-L6-v2" sentence-transformers/all-mpnet-base-v2

def semantic_splitter(text):
    document = Document(text=text)
    
    semantic_splitter = SemanticSplitterNodeParser(
        buffer_size=1,
        breakpoint_percentile_threshold=95,
        embed_model=HuggingFaceEmbedding(model_name="sentence-transformers/all-mpnet-base-v2")
    )
    
    nodes = semantic_splitter.get_nodes_from_documents(documents=[document])
    return [n.get_content(metadata_mode=MetadataMode.NONE) for n in nodes]

# Función para separar por párrafos, primero busca salto de doble linea, si no solo salto de linea
def paragraph_splitter(text, chunk_size=1200, chunk_overlap=200):
    
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    return chunks

def sliding_window_splitter(text, chunk_size=1200, overlap=200):
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()
        chunks.append(chunk)
        start = end - overlap

    return chunks