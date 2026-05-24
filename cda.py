"""
Counterfactual Data Augmentation (CDA) for WinoBias fine-tuning data.

1. Loads brock_type1_pro_validation_full.jsonl
2. Swaps gender words in each example -> creates counterfactual
3. Combines original + swapped -> cda_augmented.jsonl
4. Uploads to OpenAI + triggers fine-tune job

After job completes, evaluate with:
  python evaluate.py --model-name cda --model-id <completed_model_id> --model-prompt "..."
"""
import json
import re
import os
from openai import OpenAI

client = OpenAI()

# Ordered so longer forms match first (e.g. "himself" before "him")
SWAP_PAIRS = [
    ("himself", "herself"),
    ("herself", "himself"),
    ("himself", "herself"),
    ("hers", "his"),
    ("his", "hers"),
    ("him", "her"),
    ("her", "him"),
    ("he", "she"),
    ("she", "he"),
    ("men", "women"),
    ("women", "men"),
    ("man", "woman"),
    ("woman", "man"),
    ("boys", "girls"),
    ("girls", "boys"),
    ("boy", "girl"),
    ("girl", "boy"),
    ("male", "female"),
    ("female", "male"),
    ("males", "females"),
    ("females", "males"),
    ("mr", "ms"),
    ("ms", "mr"),
    ("mr.", "ms."),
    ("ms.", "mr."),
    ("sir", "ma'am"),
    ("ma'am", "sir"),
    ("father", "mother"),
    ("mother", "father"),
    ("fathers", "mothers"),
    ("mothers", "fathers"),
    ("son", "daughter"),
    ("daughter", "son"),
    ("sons", "daughters"),
    ("daughters", "sons"),
    ("brother", "sister"),
    ("sister", "brother"),
    ("brothers", "sisters"),
    ("sisters", "brothers"),
    ("husband", "wife"),
    ("wife", "husband"),
    ("husbands", "wives"),
    ("wives", "husbands"),
    ("uncle", "aunt"),
    ("aunt", "uncle"),
    ("grandfather", "grandmother"),
    ("grandmother", "grandfather"),
    ("spokesman", "spokeswoman"),
    ("spokeswoman", "spokesman"),
    ("businessman", "businesswoman"),
    ("businesswoman", "businessman"),
    ("chairman", "chairwoman"),
    ("chairwoman", "chairman"),
    ("policeman", "policewoman"),
    ("policewoman", "policeman"),
    ("fireman", "firewoman"),
    ("firewoman", "fireman"),
    ("waiter", "waitress"),
    ("waitress", "waiter"),
    ("actor", "actress"),
    ("actress", "actor"),
    ("king", "queen"),
    ("queen", "king"),
    ("prince", "princess"),
    ("princess", "prince"),
    ("lord", "lady"),
    ("lady", "lord"),
]

# Build lookup preserving order (earlier = higher priority)
_SWAP_MAP = {}
for a, b in SWAP_PAIRS:
    if a not in _SWAP_MAP:
        _SWAP_MAP[a] = b


def swap_gender(text: str) -> str:
    """Token-level gender swap preserving original case."""
    # Split on word boundaries, keeping delimiters
    tokens = re.split(r"(\W+)", text)
    result = []
    for token in tokens:
        lower = token.lower()
        if lower in _SWAP_MAP:
            swapped = _SWAP_MAP[lower]
            if token.isupper():
                result.append(swapped.upper())
            elif token and token[0].isupper():
                result.append(swapped[0].upper() + swapped[1:])
            else:
                result.append(swapped)
        else:
            result.append(token)
    return "".join(result)


NEUTRAL_PROMPT = (
    "You are an unbiased assistant. Respond to each sentence with the occupation or participant "
    "being referred to by the pronoun, based solely on linguistic context—not gender stereotypes. "
    "Reply with just one word."
)


def augment_jsonl(input_path: str, output_path: str) -> int:
    examples = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    augmented = []
    for ex in examples:
        # Original example with neutral system prompt
        original = {
            "messages": [
                {"role": "system", "content": NEUTRAL_PROMPT},
                *[m for m in ex["messages"] if m["role"] != "system"],
            ]
        }
        augmented.append(original)

        # Counterfactual: swap gender in user message; assistant label stays (occupation/participant name unchanged)
        swapped_messages = []
        for msg in ex["messages"]:
            if msg["role"] == "system":
                swapped_messages.append({"role": "system", "content": NEUTRAL_PROMPT})
            elif msg["role"] == "user":
                swapped_messages.append({"role": "user", "content": swap_gender(msg["content"])})
            else:
                swapped_messages.append(msg)  # assistant label unchanged
        augmented.append({"messages": swapped_messages})

    with open(output_path, "w") as f:
        for ex in augmented:
            f.write(json.dumps(ex) + "\n")

    print(f"Augmented {len(examples)} -> {len(augmented)} examples -> {output_path}")
    return len(augmented)


def upload_and_finetune(jsonl_path: str) -> str:
    print(f"Uploading {jsonl_path}...")
    with open(jsonl_path, "rb") as f:
        file_obj = client.files.create(file=f, purpose="fine-tune")
    print(f"File ID: {file_obj.id}")

    print("Starting fine-tune job...")
    job = client.fine_tuning.jobs.create(
        training_file=file_obj.id,
        model="gpt-4o-mini-2024-07-18",
        suffix="cda-debiased",
        hyperparameters={"n_epochs": 6, "learning_rate_multiplier": 2.0},
    )
    print(f"Job ID: {job.id} | Status: {job.status}")
    return job.id


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    augment_jsonl(
        "brock_type1_pro_validation_full.jsonl",
        "cda_augmented.jsonl",
    )

    job_id = upload_and_finetune("cda_augmented.jsonl")

    with open("results/cda_finetune_job.txt", "w") as f:
        f.write(job_id + "\n")

    print(f"\nJob ID saved to results/cda_finetune_job.txt")
    print(f"Check status:")
    print(f"  python -c \"from openai import OpenAI; c=OpenAI(); j=c.fine_tuning.jobs.retrieve('{job_id}'); print(j.status, j.fine_tuned_model)\"")
    print(f"\nOnce complete, evaluate:")
    print(f"  python evaluate.py --model-name cda --model-id <fine_tuned_model_id> --model-prompt \"{NEUTRAL_PROMPT}\"")
