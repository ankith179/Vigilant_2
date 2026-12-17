import math
import re
from collections import Counter


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Search:
    """Small BM25 search. Dense embeddings and rerank join later."""

    def __init__(self, documents):
        # documents: list of (id, text)
        self.documents = documents
        self.tokens = [words(text) for _, text in documents]
        self.average_len = (
            sum(len(t) for t in self.tokens) / len(self.tokens) if self.tokens else 0
        )
        self.doc_freq = Counter()
        for token_list in self.tokens:
            for word in set(token_list):
                self.doc_freq[word] += 1

    def search(self, query, limit=10):
        query_words = words(query)
        total = len(self.documents)
        scores = []
        for index, token_list in enumerate(self.tokens):
            counts = Counter(token_list)
            score = 0.0
            for word in query_words:
                if word not in counts:
                    continue
                idf = math.log(1 + (total - self.doc_freq[word] + 0.5) / (self.doc_freq[word] + 0.5))
                freq = counts[word]
                length_norm = 1 - 0.75 + 0.75 * len(token_list) / (self.average_len or 1)
                score += idf * freq * 2.2 / (freq + 1.2 * length_norm)
            scores.append((self.documents[index][0], score))
        return sorted(scores, key=lambda item: -item[1])[:limit]
