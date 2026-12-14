from checker import check_claims


REFERENCE = """
Customers can cancel their subscription at any time.
Refunds are available within 14 days of purchase.
The platform offers a free 7-day trial.
Certificates are provided after course completion.
"""

EXAMPLES = [
    {
        "name": "Fully Supported",
        "answer": (
            "Customers can cancel their subscription at any time. "
            "The platform offers a free 7-day trial."
        ),
        "expected": ["SUPPORTED", "SUPPORTED"]
    },
    {
        "name": "Unsupported",
        "answer": (
            "The platform provides free laptops to students."
        ),
        "expected": ["UNSUPPORTED"]
    },
    {
        "name": "Partially Supported",
        "answer": (
            "Refunds are available within 14 days of purchase. "
            "Students receive lifetime career counselling."
        ),
        "expected": ["SUPPORTED", "UNSUPPORTED"]
    },
    {
        "name": "Contradiction",
        "answer": (
            "Customers cannot cancel their subscription."
        ),
        "expected": ["CONTRADICTED"]
    },
    {
        "name": "Off Topic",
        "answer": (
            "The Eiffel Tower is located in Paris."
        ),
        "expected": ["UNSUPPORTED"]
    }
]


if __name__ == "__main__":
    for example in EXAMPLES:
        print("\n" + "=" * 50)
        print("Case:", example["name"])
        print("=" * 50)

        results = check_claims(
            REFERENCE,
            example["answer"]
        )

        for result in results:
            print("\nClaim:", result["claim"])
            context = " ".join(result["retrieved_sentences"])
            print("NLI context:", context or "Full policy (no keyword overlap)")
            print("Verdict:", result["verdict"])
            print("Confidence:", f"{result['confidence']:.2%}")
