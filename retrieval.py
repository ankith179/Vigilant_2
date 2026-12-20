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
import sys
from collections import Counter
from functools import lru_cache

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
HEADER_WEIGHT = 0  # extra copies of symbol/docstring header tokens;
# dev-tuned 2026-12-18 pooled dev n=222: 0 exact 199 vs 194 at 2
BM25_K1 = 1.2
BM25_B = 0.75
CLAUSE_WEIGHT = 1.0  # per-clause fusion bonus scale in search()
# Rerank weights: incoming, symbol, substring, acronym, clause,
# phrase, number, rare. Dev-tuned only; see README tuning note.
RERANK_WEIGHTS = (2.0, 0.6, 0.5, 1.0, 0.5, 0.4, 0.5, 0.8)
_model = None        # cached embedding model, or False if unavailable
_feature_cache = {}  # feature -> (dim, sign), md5 is the hot spot


@lru_cache(maxsize=50000)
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


_words_cache = {}


def words(text):
    """Stemmed tokens, snake_case/camelCase split, numbers kept.

    Cached by exact text (bounded): rerank/rules re-tokenise the
    same chunk texts every case in a full-repo corpus.
    """
    cached = _words_cache.get(text)
    if cached is not None:
        return list(cached)
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    tokens = re.findall(r"[a-z0-9]+", spaced.lower())
    # Intern tokens: counters/token caches over a 100k-chunk
    # corpus otherwise hold a distinct string object per chunk
    # per word. Values are identical; only sharing changes.
    result = tuple(sys.intern(str(int(t)) if t.isdigit()
                              else _stem(t)) for t in tokens)
    if len(_words_cache) < 20000:
        _words_cache[text] = result
    return list(result)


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


_vector_cache = {}


def _hash_vector(tokens):
    """Sparse signed hash embedding of tokens and bigrams.

    Cached by token-list identity: corpus token lists come from
    _token_cache and repeat across per-case corpus rebuilds, so
    re-embedding every chunk per case dominated dev runtime.
    The cache holds the token list, so its id cannot be reused
    by a different list while cached.
    """
    cached = _vector_cache.get(id(tokens))
    if cached is not None and cached[0] is tokens:
        return cached[1]
    vector = _hash_vector_uncached(tokens)
    if len(_vector_cache) >= 20000:
        _vector_cache.clear()
    _vector_cache[id(tokens)] = (tokens, vector)
    return vector


def _hash_vector_uncached(tokens):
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
            if len(_feature_cache) < 50000:
                _feature_cache[feature] = cached
        dim, sign = cached
        vector[dim] = vector.get(dim, 0.0) \
            + sign * (1 + math.log(count))
    norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
    return {dim: value / norm for dim, value in vector.items()}


_counter_cache = {}


class _CompactCounter:
    """Word counts as sorted interned words + count array.

    A dict per document was a large Search memory cost on
    100k-chunk repositories. get/iter/keys match the Counter
    uses in this module; counts are identical integers.
    """
    __slots__ = ("_words", "_counts")

    def __init__(self, tokens):
        from array import array
        items = sorted(Counter(tokens).items())
        self._words = tuple(word for word, _ in items)
        self._counts = array("I", [count for _, count in items])

    def get(self, word, default=None):
        from bisect import bisect_left
        index = bisect_left(self._words, word)
        if index < len(self._words) and self._words[index] == word:
            return self._counts[index]
        return default

    def __iter__(self):
        return iter(self._words)

    def keys(self):
        return self._words


def _counter(tokens):
    cached = _counter_cache.get(id(tokens))
    if cached is not None and cached[0] is tokens:
        return cached[1]
    counter = _CompactCounter(tokens)
    if len(_counter_cache) >= 20000:
        _counter_cache.clear()
    _counter_cache[id(tokens)] = (tokens, counter)
    return counter


def _unique(tokens):
    return _counter(tokens).keys()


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
    import hashlib as _hl
    _h = _hl.blake2b(digest_size=16)
    for _doc_id, _text in documents:
        _h.update(_doc_id.encode()); _h.update(b"\0")
        _h.update(str(id(_text)).encode()); _h.update(b"\0")
        _h.update(str(hash(_text)).encode()); _h.update(b"\0")
    key = _h.digest()
    if key not in _search_cache:
        derived = None
        for old in list(_search_cache.values()):
            derived = old._derive(documents)
            if derived is not None:
                break
        if len(_search_cache) >= 1:
            _search_cache.clear()
        _search_cache[key] = derived or Search(documents)
    return _search_cache[key]


def _compact_vector(vector):
    """Sparse vector dict -> (dims array, values array).

    A dict per document was the largest Search memory cost on
    very large repositories (166k chunks OOM, sealed26 ledger);
    paired arrays hold identical double values. Dimensions
    above the array range keep the dict form.
    """
    from array import array
    if not vector or max(vector) > 65535:
        return vector
    items = sorted(vector.items())
    return (array("H", [d for d, _ in items]),
            array("d", [v for _, v in items]))


def _vector_items(vector):
    if isinstance(vector, tuple):
        return zip(vector[0], vector[1])
    return vector.items()


def _vector_get(vector, dim):
    if isinstance(vector, tuple):
        # dims are sorted; bisect, not linear scan (linear scan
        # made dense retrieval quadratic on large corpora).
        from bisect import bisect_left
        index = bisect_left(vector[0], dim)
        if index < len(vector[0]) and vector[0][index] == dim:
            return vector[1][index]
        return 0.0
    return vector.get(dim, 0.0)


def _vector_len(vector):
    return len(vector[0]) if isinstance(vector, tuple) else len(vector)


class Search:
    """Clause BM25 plus dense hash-embedding bonus over AST chunks.

    Memory scale (2026-12-20): token lists are not retained
    after counters/vectors/doc_freq are built, only lengths;
    vectors are paired arrays, not per-document dicts. Scores
    are identical to the retained-token form.
    """
    __slots__ = ("documents", "lengths", "counters", "_total_len",
                 "average_len", "doc_freq", "_query_cache", "vectors")

    def __init__(self, documents):
        from array import array
        self.documents = documents  # list of (id, text)
        # Streaming build: retaining every token list and vector
        # dict until the end set the peak RSS on very large
        # repositories, even though the compact form is small.
        self.lengths = array("I")
        self.counters = []
        self.vectors = []
        self.doc_freq = Counter()
        embedded = _embed([text for _, text in documents])
        for index, (_, text) in enumerate(documents):
            key = (HEADER_WEIGHT, text)
            cached = _token_cache.get(key)
            if cached is None:
                header = " ".join(
                    line for line in text.splitlines()
                    if line.startswith(("symbol ", "docstring ")))
                cached = words(text) + words(header) * HEADER_WEIGHT
                if len(_token_cache) < 20000:
                    _token_cache[key] = cached
            self.lengths.append(len(cached))
            counter = _counter(cached)
            self.counters.append(counter)
            for word in counter:
                self.doc_freq[word] += 1
            raw = embedded[index] if embedded else _hash_vector(cached)
            self.vectors.append(_compact_vector(raw))
        self._total_len = sum(self.lengths)
        self.average_len = (
            self._total_len / len(documents) if documents else 0)
        self._query_cache = {}

    def _derive(self, documents):
        """Exact Search for a corpus differing by few documents."""
        if os.environ.get("VIGILANT_EMBED_MODEL"):
            return None
        from array import array
        # Index by document id; duplicate ids fall back to a
        # fresh Search rather than guessing pairing.
        index_by_id = {}
        for index, doc in enumerate(self.documents):
            if doc[0] in index_by_id:
                return None
            index_by_id[doc[0]] = index
        lengths, counters, vectors = array("I"), [], []
        added_counters, reused = [], set()
        seen_ids = set()
        for doc in documents:
            if doc[0] in seen_ids:
                return None
            seen_ids.add(doc[0])
            index = index_by_id.get(doc[0])
            if index is not None and self.documents[index] == doc:
                reused.add(index)
                lengths.append(self.lengths[index])
                counters.append(self.counters[index])
                vectors.append(self.vectors[index])
            else:
                key = (HEADER_WEIGHT, doc[1])
                cached = _token_cache.get(key)
                if cached is None:
                    header = " ".join(
                        line for line in doc[1].splitlines()
                        if line.startswith(("symbol ", "docstring ")))
                    cached = words(doc[1]) + words(header) * HEADER_WEIGHT
                    if len(_token_cache) < 20000:
                        _token_cache[key] = cached
                counter = _counter(cached)
                lengths.append(len(cached))
                counters.append(counter)
                vectors.append(_compact_vector(_hash_vector(cached)))
                added_counters.append(counter)
        removed = [i for i in range(len(self.documents))
                   if i not in reused]
        if len(added_counters) + len(removed) > 200:
            return None
        new = object.__new__(Search)
        new.documents = documents
        new.lengths = lengths
        new.counters = counters
        new.vectors = vectors
        new._total_len = sum(lengths)
        new.average_len = (new._total_len / len(lengths)
                           if lengths else 0)
        new.doc_freq = Counter(self.doc_freq)
        for index in removed:
            for word in self.counters[index]:
                new.doc_freq[word] -= 1
                if new.doc_freq[word] <= 0:
                    del new.doc_freq[word]
        for counter in added_counters:
            for word in counter:
                new.doc_freq[word] += 1
        new._query_cache = {}
        return new

    def _scores(self, query):
        query_words = words(_clean_query(query))
        total = len(self.documents)
        idf = {word: math.log(
            1 + (total - self.doc_freq[word] + 0.5)
            / (self.doc_freq[word] + 0.5))
            for word in set(query_words) if word in self.doc_freq}
        scores = []
        average = self.average_len or 1
        for index, counts in enumerate(self.counters):
            score = 0.0
            norm = None
            for word in query_words:
                freq = counts.get(word)
                if not freq:
                    continue
                if norm is None:
                    norm = 1 - BM25_B + BM25_B * self.lengths[index] \
                        / average
                score += idf[word] * freq * (BM25_K1 + 1) / (freq + BM25_K1 * norm)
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
            if len(vector) > _vector_len(doc_vector):
                score = sum(v * vector.get(d, 0.0)
                            for d, v in _vector_items(doc_vector))
            else:
                score = sum(v * _vector_get(doc_vector, d)
                            for d, v in vector.items())
            scored.append((doc_id, score))
        return sorted(scored, key=lambda item: -item[1])[:limit]

    def hybrid(self, query, limit=50):
        key = (query, limit)
        if key in self._query_cache:
            return list(self._query_cache[key])
        result = self._hybrid(query, limit)
        self._query_cache[key] = tuple(result)
        return result

    def _hybrid(self, query, limit=50):
        """Clause BM25 (normalised) + dense bonus, whole and clause."""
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
