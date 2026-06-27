import sys

sys.path.insert(0, ".")
from app.services import vectorstore
from app.services.retrieval import _bm25_rank

if len(sys.argv) < 2:
    print("Usage: python test_inspect_chunks.py <job_id>")
    sys.exit(1)

job_id = sys.argv[1]
collection = vectorstore.get_or_create_collection(job_id)
chunks = vectorstore.get_all_chunks(collection)
print(f"Total chunks in index: {len(chunks)}")

matches = [c for c in chunks if "india" in c["text"].lower()]
print(f"Chunks containing the literal word 'india': {len(matches)}")
for c in matches:
    print(f"  start={c['start_ts']:.1f}s end={c['end_ts']:.1f}s")
    print(f"    {c['text'][:250]}")

print()
question = "is there any information about india"
bm25_top = _bm25_rank(question, chunks, top_k=10)
match_ids = {c["id"] for c in matches}
print(f"BM25-only top 10 chunk ids for the question '{question}':")
print(" ", bm25_top)
print("Of those, which actually contain 'india':", [i for i in bm25_top if i in match_ids])
