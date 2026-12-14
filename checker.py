import re
import torch
from retrieval import PolicyIndex

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
)

model.eval()

def extract_claims(answer):
    sentences = re.split(r'(?<=[.!?])\s+|\n+', answer.strip())

    claims = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return claims

def verify_claim(reference, claim):
    inputs = tokenizer(
        reference,
        claim,
        return_tensors="pt"
    )

    if inputs["input_ids"].shape[1] > model.config.max_position_embeddings:
        raise ValueError("Reference and claim exceed the model's token limit.")

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    label = model.config.id2label[predicted_class].lower()

    confidence = probabilities[0][predicted_class].item()

    verdict_mapping = {
        "entailment": "SUPPORTED",
        "contradiction": "CONTRADICTED",
        "neutral": "UNSUPPORTED"
    }

    return {
        "claim": claim,
        "verdict": verdict_mapping[label],
        "confidence": round(confidence, 4)
    }

def check_claims(reference, answer):
    if not reference.strip():
        raise ValueError("Reference cannot be empty.")

    if not answer.strip():
        raise ValueError("Answer cannot be empty.")

    claims = extract_claims(answer)
    policy = PolicyIndex(extract_claims(reference))

    results = []

    for claim in claims:
        sentences = policy.retrieve(claim)
        # A paraphrase may share no words with the policy.
        context = " ".join(sentences) if sentences else reference
        result = verify_claim(context, claim)
        result["retrieved_sentences"] = sentences
        results.append(result)

    return results
