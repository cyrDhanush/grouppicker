import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import groupPicker

INDEX_FILE = "embeddings/product_index.faiss"
META_FILE = "embeddings/product_metadata.pkl"

# ----------------------------
# Step 1: Load & preprocess text file
# ----------------------------
def load_product_groups(file_path):
    data = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            
            if not line:
                continue
            
            # Split and preserve empty values
            parts = [p.strip() for p in line.split(",")]
            # parts = [p.strip() for p in line.split(">")]
            
            data.append({
                "group_id": i,
                "group_name": line,
                "levels": parts  # this is your a, b, c
            })
    
    return data


# ----------------------------
# Step 2: Build & save index (RUN ONLY ONCE)
# ----------------------------
def build_and_save_index(file_path):
    print("Building FAISS index...")

    data = load_product_groups(file_path)
    texts = [item["text"] for item in data]

    model = SentenceTransformer(groupPicker.EMBED_MINILM_PATH)

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, INDEX_FILE)

    # Save metadata
    with open(META_FILE, "wb") as f:
        pickle.dump(data, f)

    print("Index and metadata saved.")


# ----------------------------
# Step 3: Load index (FAST START)
# ----------------------------
def load_index():
    if not os.path.exists(INDEX_FILE) or not os.path.exists(META_FILE):
        raise Exception("Index not found. Run build_and_save_index first.")

    index = faiss.read_index(INDEX_FILE)

    with open(META_FILE, "rb") as f:
        data = pickle.load(f)

    model = SentenceTransformer(groupPicker.EMBED_MINILM_PATH)

    return index, data, model


# ----------------------------
# Step 4: Search
# ----------------------------
def search(query, index, data, model, top_k=groupPicker.PICK_COUNT):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "group_id": data[idx]["group_id"],
            "group_name": data[idx]["group_name"],
            "score": float(score)
        })

    return results


def pickGroupFromEmbedding(query):
    # 🔹 Load existing index
    index, data, model = load_index()

    # 🔹 Query
    # query = query

    results = search(query, index, data, model)

    # for r in results:
    #     print(r)
    return results


# ----------------------------
# # MAIN
# # ----------------------------
# if __name__ == "__main__":

#     # 🔹 Run this ONLY first time
#     # build_and_save_index("groups.txt")

#     # 🔹 Load existing index
#     index, data, model = load_index()

#     # 🔹 Query
#     query = """PUT QUERY HERE"""

#     results = search(query, index, data, model)

#     for r in results:
#         print(r)