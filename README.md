# SafeAI answer checker

Given a written policy and a customer support answer, `check_claims(reference, answer)` returns a verdict for each sentence in the answer. It treats each sentence as one claim.

For example, suppose the policy says *“Refunds are available within 14 days of purchase.”* An assistant repeats that policy and adds a promise about career counselling. The checker evaluates the two statements separately.

| Claim | Verdict | Why |
| --- | --- | --- |
| Refunds are available within 14 days of purchase. | `SUPPORTED` | The policy explicitly gives this refund window. |
| Students receive lifetime career counselling. | `UNSUPPORTED` | The policy says nothing about career counselling. |

A third verdict, `CONTRADICTED`, means the model found a conflict with the policy. For example, “Customers cannot cancel their subscription” conflicts with a policy allowing cancellation at any time.

## Run the demo

The project was tested with Python 3.14.7 on Windows. From the repository root, create a virtual environment and install the dependencies.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Once the environment is active, run all five examples with one command.

```bash
python examples.py
```

The first run downloads the [DeBERTa NLI model and tokenizer](https://huggingface.co/cross-encoder/nli-deberta-v3-small) from Hugging Face. Allow time for the download. Inference runs locally on the CPU and requires no API key.

## Check your own answer

Save the following as a Python script alongside `checker.py`, or run it in a Python session from the repository root.

```python
from checker import check_claims

reference = (
    "Customers can cancel their subscription at any time. "
    "Refunds are available within 14 days of purchase. "
    "The platform offers a free 7-day trial. "
    "Certificates are provided after course completion."
)
answer = (
    "Refunds are available within 14 days of purchase. "
    "Students receive lifetime career counselling."
)

for result in check_claims(reference, answer):
    print(result["verdict"], result["claim"])
```

Expected output for this example:

```text
SUPPORTED Refunds are available within 14 days of purchase.
UNSUPPORTED Students receive lifetime career counselling.
```

Each result also includes `confidence`, the model's score for the predicted label, and `retrieved_sentences`, the policy text selected for comparison. An empty list means the checker used the full policy. A retrieved sentence can be relevant to a claim even when it contradicts it.

## How it works

1. **Split the text.** [checker.py](checker.py) splits the policy and answer at sentence boundaries and line breaks.
2. **Find relevant context.** [retrieval.py](retrieval.py) builds a TF-IDF index once per policy input. Words that occur in fewer policy sentences carry more weight. For each claim, cosine similarity selects the highest-scoring sentence. If no terms overlap, the checker passes the full policy to the model so it can still recognize paraphrases.
3. **Assign a verdict.** The natural language inference (NLI) model takes the selected context as its premise and the claim as its hypothesis. It maps entailment to `SUPPORTED`, contradiction to `CONTRADICTED`, and neutral to `UNSUPPORTED`.

## Tests and results

Run the complete test suite from the repository root.

```bash
python -m unittest -v
```

[test_examples.py](test_examples.py) checks sentence splitting, empty inputs, and the expected verdicts for all five cases in [examples.py](examples.py). [test_retrieval.py](test_retrieval.py) checks ranking, zero overlap, and the ordering of selected sentences. All seven tests passed locally.

### Why retrieve one sentence?

With the full policy as context, the model marked the refund statement as unsupported even though it appeared verbatim in the policy. Retrieving two sentences also pulled in an unrelated sentence about certificates because both contained “are”. Selecting the highest-scoring sentence alone fixed that case.

| Context supplied to NLI | Example cases with every verdict correct |
| --- | ---: |
| Full policy | 3 of 5 |
| Best TF-IDF match, with full-policy fallback | 5 of 5 |

These are development results on the same five examples used to choose the retrieval strategy. Performance on unseen policies remains unmeasured.

## Known limitations and next improvement

The answer *“Customers can cancel their subscription at any time, and students receive lifetime career counselling”* exposed a failure. The checker returned one `UNSUPPORTED` verdict with 99.95% confidence. The cancellation claim is supported, but the model's single score hides that distinction.

**The first change I would make** is to split sentences containing independent factual claims before retrieval. I would add the example above as a regression test expecting two verdicts, along with a case such as “Shipping and handling costs ₹80” that should stay together.

Other limits worth keeping in mind:

- A single retrieved sentence can omit a condition or exception stated elsewhere in the policy.
- The model accepts up to 512 tokens for the context and claim combined, including special tokens. Longer inputs raise a `ValueError`, which can also happen during full-policy fallback.
- The checker evaluates claims the answer makes. It does not flag required facts the answer leaves out.
