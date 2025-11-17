import faiss
import os
import json

BASE_DIR = os.path.dirname(__file__)
DISEASE_INDEX_PATH = os.path.join(BASE_DIR, "disease_index.faiss")
DISEASE_META_PATH = os.path.join(BASE_DIR, "disease_index_meta.json")

index = faiss.read_index(DISEASE_INDEX_PATH)
print(f"FAISS index dim = {index.d}")

if os.path.exists(DISEASE_META_PATH):
    with open(DISEASE_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    print("Keys in disease_index_meta.json:", list(meta.keys()))
    if "embedding_model" in meta:
        print("Embedding model used:", meta["embedding_model"])
