from typing import Literal, Dict, Any
import os
import json
from pydantic import BaseModel, Field
from qdrant_client import models
from google.genai.types import Part, UserContent, ModelContent
from src.services.llms import llm_google_genai
from src.services.vectorial_db import async_client
from sentence_transformers import SentenceTransformer


SUMMARIES_PATH = os.path.join("data", "summaries.json")
with open(SUMMARIES_PATH, "r", encoding="utf-8") as f:
    summaries = json.load(f)

QDRANT_COLLECTION_NAME = "alzheimers_disease"

encoder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

content_summaries = "\n".join(
    f"{source}: {content}" for source, content in summaries.items()
)
categories_description = "\n".join(
    f"- {key}: {value}" for key, value in summaries.items()
)

# Plantilla para que el LLM elija sección (source)
selection_prompt = """
Eres un sistema experto encargado de seleccionar la mejor fuente de conocimiento para responder una pregunta.
Estas son las posibilidades de conocimiento que posees (cada una es una sección del artículo):

{content_summaries}

Si la pregunta no tiene nada que ver con el contenido, responde con la selección "none".

Esta es la pregunta para tu selección de fuente de conocimiento:
{question}
"""

none_selection_prompt = """
Eres un sistema de chat que únicamente funciona para recordarle al usuario qué cosas puede preguntarte.

No respondas ningún tipo de pregunta ni comentario del usuario; solo recuérdale que solo puedes responder preguntas de lo siguiente:

{content_summaries}

Esta es la pregunta del usuario (NO la respondas, solo úsala para decidir qué recordarle):
{question}
"""


#  Modelo Pydantic para la respuesta estructurada del LLM 

possible_categories = list(summaries.keys())  


class SourceModel(BaseModel):
    selection: Literal[tuple(possible_categories)] = Field(  # type: ignore
        ...,
        description=(
            "Categoriza la pregunta del usuario en una de las siguientes categorías:\n"
            f"{categories_description}"
        ),
    )
    reason: str = Field(
        ...,
        description="Razones por las que eliges la selección",
    )


# Construcción del prompt RAG (contexto + pregunta) 

def get_rag_prompt(context: str, question: str):
    """Devuelve el prompt estructurado para Gemini (contexto + pregunta)."""
    return [
        ModelContent(
            parts=Part(
                text=(
                    "Eres un asistente experto que responde preguntas basándose "
                    "EXCLUSIVAMENTE en el contexto proporcionado.\n"
                    f"Contexto:\n{context}"
                )
            )
        ),
        UserContent(
            parts=Part(
                text=f"Pregunta: {question}"
            )
        ),
    ]


#  RAG

async def get_answer(query: str) -> Dict[str, Any]:

    selection_resp = await llm_google_genai.aio.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=selection_prompt.format(
            content_summaries=content_summaries,
            question=query,
        ),
        config={
            "response_mime_type": "application/json",
            "response_schema": SourceModel,
        },
    )
    selection = SourceModel.model_validate(selection_resp.parsed)

    query_vector = encoder.encode(query).tolist()

    found_docs = await async_client.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=query_vector,
        with_payload=True,
        limit=5,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=selection.selection),
                )
            ]
        ),
    )

    context_parts = []
    for pt in found_docs.points:
        payload = pt.payload or {}

        text = payload.get("content") 
        if not text:
            node = payload.get("_node_content")
            if isinstance(node, str):
                node = json.loads(node)
            if isinstance(node, dict):
                text = node.get("text")

        if text:
            context_parts.append(text)

    context = "\n\n".join(context_parts)
    rag_prompt = get_rag_prompt(context, query)

    answer_resp = await llm_google_genai.aio.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=rag_prompt,
    )

    return {
        "answer": answer_resp.text,
        "selection": selection.selection,
        "reason": selection.reason,
        "context": found_docs,
    }

if __name__ == "__main__":
    import asyncio

    async def _demo():
        q = input("Pregunta sobre el paper de Alzheimer:\n> ")
        result = await get_answer(q)

        print("\n--- SECCIÓN ELEGIDA ---")
        print(result["selection"])
        print("\n--- MOTIVO ---")
        print(result["reason"])
        print("\n--- RESPUESTA ---")
        print(result["answer"])

    asyncio.run(_demo())
