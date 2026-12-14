"""Rank policy sentences by cosine similarity between TF-IDF vectors."""

import math
import re
from collections import Counter


def terms(text):
    words = re.findall(r"\w+", text.casefold())
    return [word for word in words if word not in {"a", "an", "the", "is", "of", "to", "in"}]


def unit_vector(words, idf):
    weights = {
        word: count * idf[word]
        for word, count in Counter(words).items()
        if word in idf
    }
    length = math.sqrt(sum(weight ** 2 for weight in weights.values()))
    return {word: weight / length for word, weight in weights.items()}


class PolicyIndex:
    def __init__(self, sentences):
        self.sentences = sentences
        documents = [terms(sentence) for sentence in sentences]
        # Each word counts at most once per sentence for document frequency.
        frequency = Counter(word for doc in documents for word in set(doc))
        self.idf = {
            word: 1 + math.log((1 + len(documents)) / (1 + count))
            for word, count in frequency.items()
        }
        self.vectors = [unit_vector(doc, self.idf) for doc in documents]

    def retrieve(self, claim, top_k=1):
        query = unit_vector(terms(claim), self.idf)
        scores = []
        for index, vector in enumerate(self.vectors):
            # The dot product of two unit vectors is their cosine similarity.
            score = sum(weight * vector.get(word, 0) for word, weight in query.items())
            if score > 0:
                scores.append((index, score))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        # Preserve policy order when combining the selected sentences for NLI.
        return [self.sentences[i] for i, _ in sorted(scores[:top_k])]
