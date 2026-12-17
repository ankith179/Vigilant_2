"""Hybrid retrieval: clause BM25 + dense hash embeddings + rerank.

BM25 stays primary. Dense scores enter as a small rank-decayed bonus
(equal-weight RRF fusion diluted BM25 on dev and was rejected there).
Dense vectors are signed hash embeddings of stemmed tokens/bigrams,
so no model download is needed; a real embedding model is used only
when VIGILANT_EMBED_MODEL is set and sentence-transformers imports,
with hash fallback on any failure. Rerank is deterministic lexical,
NOT a cross-encoder model.
"""
import hashlib
import math
import os
import re
from collections import Counter

from parser import split_clauses

SYNONYMS = {
    "print": ("display", "show"), "display": ("print",),
    "return": ("give",), "check": ("validate", "verify"),
    "validate": ("check", "verify"), "reject": ("refuse", "deny"),
    "accept": ("allow",), "remove": ("delete",),
    "create": ("make", "build"), "get": ("fetch", "retrieve"),
    "save": ("store", "record"), "store": ("save", "record"),
}
DENSE_WEIGHT = 0.2   # dev-tuned bonus weight, BM25 normalised to 1
HASH_DIM = 512
_model = None        # cached embedding model, or False if unavailable


def _stem(word):
    """Light suffix stem: prints->print, formatting->format."""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 3 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
        if len(word) > 3 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 4 and word.endswith(("ses", "xes", "zes",
                                          "ches", "shes")):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") \
            and not word.endswith("ss"):
        word = word[:-1]
    return word


def words(text):
    """Stemmed tokens, snake_case/camelCase split, numbers kept."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [str(int(t)) if t.isdigit() else _stem(t) for t in tokens]


def _query_tokens(text):
    """Query tokens plus small generic synonym expansion."""
    out = []
    for word in words(text):
        out.append(word)
        out.extend(SYNONYMS.get(word, ()))
    return out


def _hash_vector(tokens):
    """Sparse signed hash embedding of tokens and bigrams."""
    counts = Counter(tokens)
    for pair in zip(tokens, tokens[1:]):
        counts[" ".join(pair)] += 0.7
    vector = {}
    for feature, count in counts.items():
        digest = int(hashlib.md5(feature.encode()).hexdigest(), 16)
        dim = digest % HASH_DIM
        sign = 1.0 if digest >> 127 else -1.0
        vector[dim] = vector.get(dim, 0.0) \
            + sign * (1 + math.log(count))
    norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
    return {dim: value / norm for dim, value in vector.items()}


def _embed(texts):
    """Real embeddings when configured and importable, else None."""
    global _model
    name = os.environ.get("VIGILANT_EMBED_MODEL")
    if not name:
        return None
    try:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(name)
        if _model is False:
            return None
        rows = _model.encode(texts, normalize_embeddings=True)
        return [{i: float(v) for i, v in enumerate(row) if v}
                for row in rows]
    except Exception:
        _model = False
        return None


def rrf(rankings, weights=None, k=60):
    """Reciprocal-rank fusion of ranked (id, score) lists."""
    weights = weights or [1.0] * len(rankings)
    fused = Counter()
    for ranking, weight in zip(rankings, weights):
        for rank, (doc_id, score) in enumerate(ranking, start=1):
            if score > 0:
                fused[doc_id] += weight / (k + rank)
    return sorted(fused.items(), key=lambda item: -item[1])


def balance_kinds(ranked, kinds, head=20):
    """Interleave code/test in the head so tiny test chunks and stub
    code are not buried under long code chunks. Within-kind order and
    the tail are preserved; evidence needs both kinds."""
    queues = {kind: [pair for pair in ranked if kinds.get(pair[0]) == kind]
              for kind in ("code", "test")}
    out, seen = [], set()
    while len(out) < min(head, len(ranked)) \
            and (queues["code"] or queues["test"]):
        for kind in ("code", "test"):
            if queues[kind]:
                pair = queues[kind].pop(0)
                out.append(pair)
                seen.add(pair[0])
    return out + [pair for pair in ranked if pair[0] not in seen]


class Search:
    """Clause BM25 plus dense hash-embedding bonus over AST chunks."""

    def __init__(self, documents):
        self.documents = documents  # list of (id, text)
        self.tokens = [words(text) for _, text in documents]
        self.average_len = (
            sum(len(t) for t in self.tokens) / len(self.tokens)
            if self.tokens else 0)
        self.doc_freq = Counter()
        for token_list in self.tokens:
            for word in set(token_list):
                self.doc_freq[word] += 1
        embedded = _embed([text for _, text in documents])
        self.vectors = embedded or [_hash_vector(t) for t in self.tokens]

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
                norm = 1 - 0.75 + 0.75 * len(token_list) \
                    / (self.average_len or 1)
                score += idf * freq * 2.2 / (freq + 1.2 * norm)
            scores.append((self.documents[index][0], score))
        return scores

    def search(self, query, limit=10, clauses=False):
        """BM25 ranking. With clauses=True, fuse per-clause rankings
        so a chunk matching one obligation is not buried by the rest.
        """
        whole = dict(self._scores(query))
        if not clauses:
            ranked = sorted(whole.items(), key=lambda item: -item[1])
            return ranked[:limit]
        fused = dict(whole)
        top = max(whole.values(), default=0.0) or 1.0
        for clause in split_clauses(query):
            clause_scores = sorted(self._scores(clause),
                                   key=lambda item: -item[1])
            for rank, (doc_id, score) in enumerate(clause_scores[:50], 1):
                if score > 0:
                    fused[doc_id] = fused.get(doc_id, 0.0) \
                        + top / (10 + rank)
        return sorted(fused.items(), key=lambda item: -item[1])[:limit]

    def dense(self, query, limit=20):
        """Dense cosine ranking; synonyms expand the query only."""
        embedded = _embed([query])
        vector = embedded[0] if embedded \
            else _hash_vector(_query_tokens(query))
        scored = []
        for (doc_id, _), doc_vector in zip(self.documents, self.vectors):
            if len(vector) > len(doc_vector):
                score = sum(v * vector.get(d, 0.0)
                            for d, v in doc_vector.items())
            else:
                score = sum(v * doc_vector.get(d, 0.0)
                            for d, v in vector.items())
            scored.append((doc_id, score))
        return sorted(scored, key=lambda item: -item[1])[:limit]

    def hybrid(self, query, limit=50):
        """Clause BM25 (normalised) + dense bonus, whole and clause.

        The dense bonus is rank-decayed and small: on dev, equal
        fusion hurt Recall@10, this form helped. Scores are relative,
        top BM25 hit is about 1.0 before the bonus.
        """
        ranked = self.search(query, limit=limit, clauses=True)
        top = max((score for _, score in ranked), default=0.0) or 1.0
        scores = {doc_id: score / top for doc_id, score in ranked}
        queries = [(query, 1.0)] + [(clause, 0.5)
                                     for clause in split_clauses(query)]
        for text, weight in queries:
            dense_ranked = self.dense(text, limit=20)
            dense_top = max((s for _, s in dense_ranked), default=0.0) or 1.0
            for rank, (doc_id, score) in enumerate(dense_ranked, start=1):
                if score > 0:
                    scores[doc_id] = scores.get(doc_id, 0.0) \
                        + DENSE_WEIGHT * weight * (score / dense_top) \
                        / (1 + rank / 10)
        return sorted(scores.items(), key=lambda item: -item[1])[:limit]


def rerank(query, ranked, documents, limit=10):
    """Deterministic lexical rerank. This is NOT a cross-encoder.

    Incoming retrieval/KG score counts double (dev: weight 1 let
    lexical noise demote KG-expanded counterparts). Adds symbol
    overlap including compound-name substrings (month in prmonth),
    acronym match (pdf = probability density function), clause
    coverage, phrase overlap, exact numbers and rare-word overlap.
    """
    if not ranked:
        return []
    query_tokens = words(query)
    query_words = set(query_tokens)
    query_numbers = {w for w in query_words if w.isdigit()}
    clauses = [set(words(c)) for c in split_clauses(query)]
    bigrams = set(zip(query_tokens, query_tokens[1:]))
    initials = "".join(w[0] for w in query_tokens
                       if w not in ("the", "system", "must", "a", "an"))
    top = max(score for _, score in ranked) or 1.0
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
        symbol_hit = len(query_words & symbol_words) \
            / max(len(symbol_words), 1)
        substring_hits = sum(
            1 for word in query_words if len(word) >= 3 and any(
                word in symbol for symbol in symbol_words
                if len(symbol) >= 3))
        substring_hit = 0.5 * substring_hits / max(len(query_words), 1)
        acronym_hit = 1.0 if initials and initials in symbol_words else 0.0
        covered = 0
        for clause in clauses:
            content = clause - {"the", "a", "an", "must", "shall", "system"}
            if content and len(content & doc_set) / len(content) >= 0.3:
                covered += 1
        clause_hit = covered / max(len(clauses), 1)
        doc_bigrams = set(zip(doc_words, doc_words[1:]))
        phrase_hit = len(bigrams & doc_bigrams) / max(len(bigrams), 1)
        number_hit = 1.0 if query_numbers and query_numbers & doc_set else 0.0
        rare_hit = sum(rare_weight[w] for w in query_words & doc_set) \
            / rare_total
        new_score = (2.0 * score / top + 0.6 * symbol_hit + substring_hit
                     + acronym_hit + 0.5 * clause_hit + 0.4 * phrase_hit
                     + 0.5 * number_hit + 0.8 * rare_hit)
        scored.append((doc_id, new_score))
    return sorted(scored, key=lambda item: -item[1])[:limit]
