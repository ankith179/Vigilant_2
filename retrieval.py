import math
import re
from collections import Counter

from parser import split_clauses


def words(text):
    """Tokens with snake_case and camelCase split, numbers kept."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [str(int(token)) if token.isdigit() else token for token in tokens]


class Search:
    """Small BM25 search over AST chunks, with clause-level queries."""

    def __init__(self, documents):
        self.documents = documents  # list of (id, text)
        self.tokens = [words(text) for _, text in documents]
        self.average_len = (
            sum(len(t) for t in self.tokens) / len(self.tokens) if self.tokens else 0)
        self.doc_freq = Counter()
        for token_list in self.tokens:
            for word in set(token_list):
                self.doc_freq[word] += 1

    def _scores(self, query):
        query_words = words(query)
        total = len(self.documents)
        scores = []
        for index, token_list in enumerate(self.tokens):
            counts = Counter(token_list)
            score = 0.0
            for word in query_words:
                if word not in counts:
                    continue
                idf = math.log(1 + (total - self.doc_freq[word] + 0.5)
                               / (self.doc_freq[word] + 0.5))
                freq = counts[word]
                norm = 1 - 0.75 + 0.75 * len(token_list) / (self.average_len or 1)
                score += idf * freq * 2.2 / (freq + 1.2 * norm)
            scores.append((self.documents[index][0], score))
        return scores

    def search(self, query, limit=10, clauses=False):
        """BM25 ranking. With clauses=True, fuse per-clause rankings.

        Fusion is reciprocal-rank style plus the whole-query score, so a
        chunk matching one obligation well is not buried by the rest.
        """
        whole = dict(self._scores(query))
        if not clauses:
            ranked = sorted(whole.items(), key=lambda item: -item[1])
            return ranked[:limit]
        fused = {doc_id: score for doc_id, score in whole.items()}
        top = max(whole.values(), default=0.0) or 1.0
        for clause in split_clauses(query):
            clause_scores = sorted(self._scores(clause), key=lambda item: -item[1])
            for rank, (doc_id, score) in enumerate(clause_scores[:50], start=1):
                if score > 0:
                    fused[doc_id] = fused.get(doc_id, 0.0) + top / (10 + rank)
        return sorted(fused.items(), key=lambda item: -item[1])[:limit]


def rerank(query, ranked, documents, limit=10):
    """Deterministic lexical rerank. This is NOT a cross-encoder model.

    Re-scores candidates by symbol overlap (query words in the chunk id),
    clause coverage, phrase (bigram) overlap and exact number match,
    on top of the incoming BM25/KG score. A real cross-encoder can
    replace this function later behind the same signature.
    """
    if not ranked:
        return []
    query_words = set(words(query))
    query_numbers = {w for w in query_words if w.isdigit()}
    clauses = [set(words(c)) for c in split_clauses(query)]
    bigrams = set(zip(words(query), words(query)[1:]))
    top = max(score for _, score in ranked) or 1.0
    # Rare query words among candidates (entity, domain, number) count
    # more than template words every candidate shares.
    doc_freq = Counter()
    for doc_id, _ in ranked:
        for word in set(words(documents.get(doc_id, ""))) & query_words:
            doc_freq[word] += 1
    total = len(ranked)
    rare_weight = {word: math.log(1 + total / (1 + doc_freq[word]))
                   for word in query_words}
    rare_total = sum(rare_weight.values()) or 1.0
    scored = []
    for doc_id, score in ranked:
        text = documents.get(doc_id, "")
        doc_words = words(text)
        doc_set = set(doc_words)
        symbol_words = set(words(doc_id))
        symbol_hit = len(query_words & symbol_words) / max(len(symbol_words), 1)
        covered = 0
        for clause in clauses:
            content = clause - {"the", "a", "an", "must", "shall", "system"}
            if content and len(content & doc_set) / len(content) >= 0.3:
                covered += 1
        clause_hit = covered / max(len(clauses), 1)
        doc_bigrams = set(zip(doc_words, doc_words[1:]))
        phrase_hit = len(bigrams & doc_bigrams) / max(len(bigrams), 1)
        number_hit = 1.0 if query_numbers and query_numbers & doc_set else 0.0
        rare_hit = sum(rare_weight[w] for w in query_words & doc_set) / rare_total
        new_score = (score / top + 0.6 * symbol_hit + 0.5 * clause_hit
                     + 0.4 * phrase_hit + 0.5 * number_hit + 0.8 * rare_hit)
        scored.append((doc_id, new_score))
    return sorted(scored, key=lambda item: -item[1])[:limit]
