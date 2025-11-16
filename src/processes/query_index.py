from qdrant_client.models import VectorParams, Distance
from qdrant_client import models as qm
from src.services.vectorial_db import client

collection_name = "alzheimers_disease"

# client.create_collection(
#     collection_name=collection_name,
#     vectors_config=VectorParams(
#         size=768,
#         distance=Distance.COSINE,
#     ),
# )

# 👇 Índice para poder filtrar por `source`
client.create_payload_index(
    collection_name=collection_name,
    field_name="source",
    field_schema=qm.PayloadSchemaType.KEYWORD,
)
