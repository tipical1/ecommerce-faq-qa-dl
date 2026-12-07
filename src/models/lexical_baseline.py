"""M0 hybrid lexical retrieval with word BM25 and character TF-IDF."""

from collections import Counter

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.text_utils import normalize_text, tokenize


def mix_scores(bm25, tfidf, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    return alpha * bm25 + (1 - alpha) * tfidf


class LexicalBaseline:
    def __init__(self, texts):
        texts = list(texts)
        if not texts:
            raise ValueError("lexical index requires a nonempty corpus")
        self.bm25 = BM25Okapi([tokenize(text) for text in texts])
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), dtype=np.float64)
        self.document_vectors = self.tfidf.fit_transform(normalize_text(text) for text in texts)

    def query_components(self, query):
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float64)
        spread = scores.max() - scores.min()
        bm25 = (scores - scores.min()) / spread if spread > 0 else np.zeros_like(scores)
        vector = self.tfidf.transform([normalize_text(query)])
        cosine = (self.document_vectors @ vector.T).toarray().ravel()
        return bm25, np.clip(cosine, 0, 1)

    @staticmethod
    def rank(bm25, tfidf, alpha, k=5):
        return np.argsort(-mix_scores(bm25, tfidf, alpha), kind="stable")[:k]

    def retrieve(self, query, alpha, k=5):
        return self.rank(*self.query_components(query), alpha, k)

    def _directional_bm25(self, query, document):
        # The AFQMC candidates are sentences outside the training index. Score
        # their term frequencies using BM25Okapi's fitted corpus parameters.
        freqs = Counter(document)
        k1, b = self.bm25.k1, self.bm25.b
        length_penalty = k1 * (1 - b + b * len(document) / self.bm25.avgdl)
        total, upper_bound = 0.0, 0.0
        for token in query:
            idf = max(0.0, self.bm25.idf.get(token, 0.0))
            frequency = freqs[token]
            upper_bound += idf
            total += idf * frequency / (frequency + length_penalty)
        # Division by the sum of maximum term contributions cancels (k1+1).
        return total / upper_bound if upper_bound else 0.0

    def pair_scores(self, left, right, alpha):
        normalized_left = [normalize_text(text) for text in left]
        normalized_right = [normalize_text(text) for text in right]
        left_vectors = self.tfidf.transform(normalized_left)
        right_vectors = self.tfidf.transform(normalized_right)
        tfidf = np.asarray(left_vectors.multiply(right_vectors).sum(axis=1)).ravel()
        scores = []
        for left_text, right_text in zip(normalized_left, normalized_right, strict=True):
            a, b = tokenize(left_text), tokenize(right_text)
            scores.append((self._directional_bm25(a, b) + self._directional_bm25(b, a)) / 2)
        return mix_scores(np.asarray(scores), np.clip(tfidf, 0, 1), alpha)

