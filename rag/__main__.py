import os
import sys

from .answer import ask, model_from_env
from .chunk import load
from .retrieve import BedrockVectors, LocalVectors, Retriever

if len(sys.argv) < 2:
    sys.exit('Usage: python -m rag "How long does vacuum keep old files?"')
mode = os.getenv("SEARCH_MODE", "bm25")
vectors = BedrockVectors if os.getenv("VECTORS") == "bedrock" else LocalVectors
result = ask(" ".join(sys.argv[1:]), Retriever(load(), vectors), model_from_env(), mode)
print(result.text + (f" ({result.problem})" if result.problem else ""))
for i, p in enumerate(result.sources, 1):
    body = "" if result.status == "answered" else "\n    " + " ".join(p.text.split())[:300]
    print(f"\n[{i}] {p.title}{body}")
