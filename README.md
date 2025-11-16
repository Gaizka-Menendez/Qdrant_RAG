# RAG sobre documento científico de Alzheimer

Este proyecto implementa un sistema Retrieval-Augmented Generation (RAG) para responder preguntas basadas en un estudio científico sobre la enfermedad de Alzheimer. Combina chunking del documento, embeddings, una base vectorial y un modelo LLM para generar respuestas fundamentadas únicamente en el contenido del artículo.

## 📂 Componentes principales

### Preprocesamiento del documento
- División del PDF original en secciones.
- Chunking semántico y por estructura.
- Generación automática de resúmenes por sección.

### Embeddings y almacenamiento
- **Modelo de embeddings**: `sentence-transformers/all-mpnet-base-v2`.
- **Base vectorial**: Qdrant Cloud.
- Almacenamiento de cada chunk con metadatos (source, chunk_id, contenido).

### Motor RAG
- Selección automática de la sección relevante mediante Gemini 2.5 Flash Lite.
- Conversión de la pregunta a embedding (MPNet).
- Recuperación de contexto desde Qdrant filtrando por sección.
- Generación final de la respuesta con Gemini usando únicamente el contexto recuperado.

## 🔄 Flujo del sistema

1. El usuario formula una pregunta.
2. Gemini identifica la sección del documento más adecuada.
3. La pregunta se convierte en embedding.
4. Qdrant devuelve los chunks más relevantes de esa sección.
5. Se construye un contexto con esos fragmentos.
6. Gemini genera la respuesta final basada en ese contexto.

## ▶️ Ejecución del proyecto

### Instalar dependencias:
```bash
uv sync
```

### Ingestar el documento en la base vectorial:
```bash
uv run python src/scripts/ingest_qdrant.py
```

### Ejecutar el motor RAG:
```bash
uv run python src/processes/rag_engine.py
```

## 🔑 Variables de entorno necesarias

Crear un archivo `.env` con:
```
GOOGLE_API_KEY=tu_api_key
QDRANT_URL=url_de_tu_qdrant_cloud
QDRANT_API_KEY=clave_qdrant
```

## 🎯 Objetivo

Proporcionar un sistema RAG modular y práctico que permita responder de forma precisa a preguntas científicas basadas en un documento especializado, facilitando la exploración y comprensión de contenido biomédico complejo.  