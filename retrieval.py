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
DENSE_WEIGHT = 0.05  # dev-tuned 2026-12-17 pooled dev n=51: exact
# 0.824 at 0.05 vs 0.745 at 0.2, R@10 0.868 vs 0.843; test untouched
HASH_DIM = 512
CHAR_WEIGHT = 0.5  # char-trigram features in hash dense, dev-tuned
BITERM_WEIGHT = 0.0  # TRIAD-style unordered word-pair features
HEADER_WEIGHT = 2  # extra copies of symbol/docstring header tokens
BM25_K1 = 1.2
BM25_B = 0.75
CLAUSE_WEIGHT = 1.0  # per-clause fusion bonus scale in search()
# Rerank weights: incoming, symbol, substring, acronym, clause,
# phrase, number, rare. Dev-tuned only; see README tuning note.
RERANK_WEIGHTS = (2.0, 0.6, 0.5, 1.0, 0.5, 0.4, 0.5, 0.8)
_model = None        # cached embedding model, or False if unavailable
_feature_cache = {}  # feature -> (dim, sign), md5 is the hot spot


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


def _clean_query(text):
    """Requirement boilerplate is not evidence: the req-id token
    matched test_mentions_req chunks and buried gold evidence."""
    text = re.sub(r"\bREQ[-_ ]?[A-Za-z]*\d+\b", " ", text, flags=re.I)
    text = re.sub(r"\bthe system must\b", " ", text, flags=re.I)
    return text


def _query_tokens(text):
    """Query tokens plus small generic synonym expansion."""
    out = []
    for word in words(_clean_query(text)):
        out.append(word)
        out.extend(SYNONYMS.get(word, ()))
    return out


def _hash_vector(tokens):
    """Sparse signed hash embedding of tokens and bigrams."""
    counts = Counter(tokens)
    for pair in zip(tokens, tokens[1:]):
        counts[" ".join(pair)] += 0.7
    if CHAR_WEIGHT:
        # Char trigrams: compound symbol names (formatweekheader)
        # share substrings with requirement words (week, header)
        # that whole-token hashing misses. Dev pooled exact
        # 138 -> 140/172, Recall@10 up on 3 of 5 dev sets.
        for token in tokens:
            for index in range(max(0, len(token) - 2)):
                counts["#" + token[index:index + 3]] += CHAR_WEIGHT
    if BITERM_WEIGHT:
        # Biterms (TRIAD): unordered co-occurring content-word pairs,
        # order-free topical signal bigrams miss after paraphrase.
        content = sorted({t for t in tokens if len(t) > 2})
        for i, first in enumerate(content):
            for second in content[i + 1:]:
                counts[first + "~" + second] += BITERM_WEIGHT
    vector = {}
    for feature, count in counts.items():
        cached = _feature_cache.get(feature)
        if cached is None:
            digest = int(hashlib.md5(feature.encode()).hexdigest(), 16)
            cached = (digest % HASH_DIM,
                      1.0 if digest >> 127 else -1.0)
            if len(_feature_cache) < 200000:
                _feature_cache[feature] = cached
        dim, sign = cached
        vector[dim] = vector.get(dim, 0.0) \
            + sign * (1 + math.log(count))
    norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
    return {dim: value / norm for dim, value in vector.items()}


_embed_cache = {}


def _embed(texts):
    """Real embeddings when configured and importable, else None.

    Cached by exact text: query/clause embeddings repeat across
    rungs and tuning runs, and re-encoding them dominated runtime.
    """
    global _model
    name = os.environ.get("VIGILANT_EMBED_MODEL")
    if not name:
        return None
    key = tuple(texts)
    if key in _embed_cache:
        return _embed_cache[key]
    try:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(name)
        if _model is False:
            return None
        rows = _model.encode(texts, normalize_embeddings=True)
        vectors = [{i: float(v) for i, v in enumerate(row) if v}
                   for row in rows]
    except Exception:
        _model = False
        return None
    if len(_embed_cache) < 512:
        _embed_cache[key] = vectors
    return vectors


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


_search_cache = {}
_token_cache = {}


def cached_search(documents):
    """Search for a corpus, cached: embedding a corpus per query made
    real-embedding runs minutes-slow. Key is the exact document list,
    so a changed corpus never reuses stale vectors. Max 2 corpora."""
    key = tuple(documents)
    if key not in _search_cache:
        if len(_search_cache) >= 2:
            _search_cache.clear()
        _search_cache[key] = Search(documents)
    return _search_cache[key]


class Search:
    """Clause BM25 plus dense hash-embedding bonus over AST chunks."""

    def __init__(self, documents):
        self.documents = documents  # list of (id, text)
        # Field weighting: symbol/docstring header tokens count twice.
        # Dev-tuned 2026-12-17 pooled dev n=51: exact 0.882 -> 0.902,
        # R@10 unchanged; intent lives in the header, body is noise.
        self.tokens = []
        for _, text in documents:
            # Token cache: full-repo corpora differ by one mutated
            # chunk per case; re-tokenising every chunk each time
            # dominated real-world evaluation runtime.
            key = (HEADER_WEIGHT, text)
            cached = _token_cache.get(key)
            if cached is None:
                header = " ".join(
                    line for line in text.splitlines()
                    if line.startswith(("symbol ", "docstring ")))
                cached = words(text) + words(header) * HEADER_WEIGHT
                if len(_token_cache) < 20000:
                    _token_cache[key] = cached
            self.tokens.append(cached)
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
        query_words = words(_clean_query(query))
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
                norm = 1 - BM25_B + BM25_B * len(token_list) \
                    / (self.average_len or 1)
                score += idf * freq * (BM25_K1 + 1) / (freq + BM25_K1 * norm)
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
                        + CLAUSE_WEIGHT * top / (10 + rank)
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
    query_tokens = words(_clean_query(query))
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
        substring_hit = substring_hits / max(len(query_words), 1)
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
        w = RERANK_WEIGHTS
        new_score = (w[0] * score / top + w[1] * symbol_hit
                     + w[2] * substring_hit + w[3] * acronym_hit
                     + w[4] * clause_hit + w[5] * phrase_hit
                     + w[6] * number_hit + w[7] * rare_hit)
        scored.append((doc_id, new_score))
    return sorted(scored, key=lambda item: -item[1])[:limit]
