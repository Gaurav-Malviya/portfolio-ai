"""Section 3 check: (1) what similarity looks like, (2) index everything, (3) search.

Run from backend/:  python -m rag.check_embeddings
"""
import time

import numpy as np

from rag import store
from rag.chunking import chunk_file, should_skip
from config import CV_DIR, PROJECTS_DIR
from rag.embeddings import embed_documents

# --- 1. Similarity between sentences ------------------------------------------
sentences = [
    "He trained federated models across ten simulated hospitals.",
    "The dissertation compares FedAvg with centralised training.",
    "The Spring Boot service exposes a REST endpoint for the cart.",
    "I like pizza.",
]
vecs = np.array(embed_documents(sentences))
sims = vecs @ vecs.T                         # vectors are normalised -> dot product = cosine
print("Cosine similarity of sentence 1 with:")
for s, score in zip(sentences, sims[0]):
    print(f"  {score:5.2f}  {s}")

# --- 2. Search the index built by `python -m rag.ingest` ----------------------
print(f"\nChunks in the index: {store.collection().count()}  (0? run: python -m rag.ingest)")
for q in ["Where did he do his master's degree?",
          "How did federated ResNet-18 perform on the Distal Tubule class?",
          "Which endpoint adds a perfume to the cart?",
          "What database does the perfume project use?"]:
    print(f"\nQ: {q}")
    for hit in store.search(q, k=3):
        m = hit["meta"]
        print(f"  {hit['score']:.3f}  {m['project']}/{m['path']}  {hit['text'].splitlines()[0][:70]}")
        print(hit)



# --- 3. Search ----------------------------------------------------------------
for q in ["Where did he do his master's degree?",
          "How did federated ResNet-18 perform on the Distal Tubule class?",
          "Which endpoint adds a perfume to the cart?"]:
    print(f"\nQ: {q}")
    for hit in store.search(q, k=3):
        m = hit["meta"]
        print(f"  {hit['score']:.3f}  {m['project']}/{m['path']}  {hit['text'].splitlines()[0][:70]}")


# # --- 3. Search ----------------------------------------------------------------
# def location(m: dict) -> str:
#     """Where in the file the chunk came from, in the most useful unit for its type."""
#     if m.get("page_start"):  # PDF → pages
#         a, b = m["page_start"], m["page_end"]
#         return f"page {a}" if a == b else f"pages {a}-{b}"
#     if m.get("cell") is not None:  # notebook → cell + lines
#         return f"cell {m['cell']}, lines {m['start_line']}-{m['end_line']}"
#     if m.get("end_line"):  # code, CV, README → lines
#         return f"lines {m['start_line']}-{m['end_line']}"
#     return ""  # overview, profile → none
# for q in ["Where did he do his master's degree?",
#           "How did federated ResNet-18 perform on the Distal Tubule class?",
#           "Which endpoint adds a perfume to the cart?",
#           "How did he managed GPU"]:
#     print(f"\nQ: {q}")
#     for hit in store.search(q, k=3):
#         m, text = hit["meta"], hit["text"]
#         print(m)
#         n = 1
#         parts, used = [], 0
#         room = 8000 - used
#         if room < 300:  # no space left for a useful chunk
#             break
#         if len(text) > room:
#             text = text[:room] + "\n…[truncated]"
#         attrs = f'id="{n}" project="{m["project"]}" file="{m["path"]}"'
#         if location(m):
#             attrs += f' location="{location(m)}"'
#         parts.append(f"<source {attrs}>\n{text}\n</source>")
#         used += len(text)
#         print("\n\n".join(parts))
#         n += 1
#         print(f"  {hit['score']:.3f}  {m['project']}/{m['path']}  {hit['text'].splitlines()[0][:70]}")
#         print('-'*20)
#
#         #
#         #
#     print('-' * 20)
#
