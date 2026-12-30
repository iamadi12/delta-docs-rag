"""Find passages by exact words (BM25), by related words (LSA or Bedrock), or by both."""
import json
import math
import os
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunk import Passage

STOP = set("a an and are as at be by can do does for from has have how i if in is it its my of on or "
           "should so that the their them there these this to was what when where which who why will "
           "with you your delta lake table tables".split())



def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.counts = [Counter(d) for d in docs]
        self.k1, self.b = k1, b
        self.lengths = np.array([len(d) for d in docs])
        seen = Counter(w for c in self.counts for w in c)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in seen.items()}
        self.unseen_idf = math.log(1 + (len(docs) + 0.5) / 0.5)

    def scores(self, query: list[str]) -> np.ndarray:
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.lengths.mean())
        total = np.zeros(len(self.counts))
        for word in set(query):
            tf = np.array([c[word] for c in self.counts])
            total += self.idf.get(word, 0) * tf * (self.k1 + 1) / (tf + norm)
        return total

    def coverage(self, query: list[str], i: int) -> float:
        """Share of the question's important words that passage i contains, from 0 to 1."""
        weight = {w: self.idf.get(w, self.unseen_idf) for w in set(query)}
        found = sum(v for w, v in weight.items() if self.counts[i][w])
        return found / sum(weight.values()) if weight else 0.0


class LocalVectors:
    """LSA: runs offline. It learns which words appear together in these pages only."""

    def __init__(self, texts: list[str]):
        self.tfidf = TfidfVectorizer(tokenizer=tokens, token_pattern=None, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=100, random_state=0)
        self.matrix = normalize(self.svd.fit_transform(self.tfidf.fit_transform(texts)))

    def scores(self, question: str) -> np.ndarray:
        return self.matrix @ normalize(self.svd.transform(self.tfidf.transform([question])))[0]


class BedrockVectors:
    """Amazon Titan embeddings. Needs AWS credentials; every passage is one paid call."""

    def __init__(self, texts: list[str], client=None):
        if client is None:
            import boto3
            client = boto3.client("bedrock-runtime")
        self.client = client
        self.matrix = np.array([self.embed(t) for t in texts])

    def embed(self, text: str) -> list[float]:
        model = os.getenv("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
        body = json.dumps({"inputText": text, "normalize": True})
        return json.loads(self.client.invoke_model(modelId=model, body=body)["body"].read())["embedding"]

    def scores(self, question: str) -> np.ndarray:
        return self.matrix @ np.array(self.embed(question))


class Retriever:
    def __init__(self, passages: list[Passage], vectors=LocalVectors):
        self.passages = passages
        texts = [f"{p.title}\n{p.text}" for p in passages]
        # Heading words count three times because headings say what a passage is about.
        self.bm25 = BM25([tokens(p.title) * 3 + tokens(p.text) for p in passages])
        self.vectors = vectors(texts)

    def search(self, question: str, k: int = 5, mode: str = "bm25") -> list[Passage]:
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(np.argsort(-self.bm25.scores(tokens(question)), kind="stable"))
        if mode in ("vector", "hybrid"):
            rankings.append(np.argsort(-self.vectors.scores(question), kind="stable"))
        # Reciprocal rank fusion: uses positions, because the two scores are on different scales.
        fused = np.zeros(len(self.passages))
        for ranking in rankings:
            fused[ranking] += 1 / (60 + np.arange(len(ranking)))
        return [self.passages[i] for i in np.argsort(-fused, kind="stable")[:k]]

    def confidence(self, question: str, found: list[Passage]) -> float:
        index = {p.id: i for i, p in enumerate(self.passages)}
        return max((self.bm25.coverage(tokens(question), index[p.id]) for p in found), default=0.0)
