import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import MODELS, HF_NAMES, LOCAL_LLM_DIR, DATASET_PATHS, GENERATED_PATH, TOP_K, SEQ_LEN
from train_gen import train as train_generator
from train_detector import train as train_detector
from generator import load_generator, generate
from detector import load_detector, evaluate, detect


PROMPT_TOKENS = 30  # tokens used as prompt (matches authors)

def load_entries(dataset: str, n: int, tokenizer) -> list[dict]:
    """Load entries that are long enough, returning prompt tokens and full text tokens."""
    path    = DATASET_PATHS[dataset]
    entries = []
    with open(path) as f:
        for line in f:
            entry     = json.loads(line)
            token_ids = tokenizer.encode(entry["text"], max_length=1024, truncation=True)
            # authors require at least 230 tokens to ensure enough for prompt + 200 generated
            if len(token_ids) < 230:
                continue
            entries.append({
                "prompt_ids":    token_ids[:PROMPT_TOKENS],
                "unwatermarked": token_ids[PROMPT_TOKENS:PROMPT_TOKENS + SEQ_LEN],  # real human text
            })
            if len(entries) == n:
                break
    return entries


def load_llm(model_name: str):
    hf_name    = HF_NAMES[model_name]
    local_path = os.path.join(LOCAL_LLM_DIR, model_name)

    if os.path.isdir(local_path):
        print(f"loading {model_name} from {local_path}")
        tokenizer = AutoTokenizer.from_pretrained(local_path)
        model     = AutoModelForCausalLM.from_pretrained(local_path, torch_dtype=torch.float32)
    else:
        print(f"{local_path} not found, downloading {hf_name}...")
        tokenizer = AutoTokenizer.from_pretrained(hf_name)
        model     = AutoModelForCausalLM.from_pretrained(hf_name, torch_dtype=torch.float32)
        os.makedirs(local_path, exist_ok=True)
        tokenizer.save_pretrained(local_path)
        model.save_pretrained(local_path)
        print(f"saved to {local_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)
    return model, tokenizer


def run_generate(model_name: str, dataset: str, n: int):
    print(f"loading {model_name}...")
    model, tokenizer = load_llm(model_name)
    embed_net, ffn   = load_generator(model_name)
    device           = next(model.parameters()).device

    entries = load_entries(dataset, n, tokenizer)
    results = []

    print(f"generating {len(entries)} watermarked + {len(entries)} non-watermarked texts from {dataset}...")
    for i, entry in enumerate(entries):
        prompt_ids = entry["prompt_ids"]

        # watermarked: generate from the prompt using the watermark processor
        prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
        wm_text     = generate(prompt_text, model, tokenizer, embed_net, ffn, model_name)
        results.append({"text": wm_text, "watermarked": True})

        # non-watermarked: use real human text from the dataset (slice after the prompt)
        plain_text = tokenizer.decode(entry["unwatermarked"], skip_special_tokens=True)
        results.append({"text": plain_text, "watermarked": False})

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(entries)} done")

    out_path = GENERATED_PATH.format(dataset=dataset, model=model_name)
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"saved to {out_path}")


def run_evaluate(model_name: str, dataset: str):
    in_path = GENERATED_PATH.format(dataset=dataset, model=model_name)
    print(f"loading generated texts from {in_path}...")

    texts, labels = [], []
    with open(in_path) as f:
        for line in f:
            entry = json.loads(line)
            texts.append(entry["text"])
            labels.append(1 if entry["watermarked"] else 0)

    _, tokenizer = load_llm(model_name)
    detector, embed_net, ffn = load_detector(model_name)

    print(f"\nevaluating on {dataset} ({len(texts)} texts)...")
    evaluate(texts, labels, tokenizer, detector, embed_net, ffn, model_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",    required=True, choices=["train_gen", "train_det", "generate", "evaluate"])
    parser.add_argument("--model",   default="gpt2", choices=list(MODELS.keys()))
    parser.add_argument("--dataset", default="c4",   choices=list(DATASET_PATHS.keys()))
    parser.add_argument("--n",       default=100, type=int, help="number of prompts to generate from")
    args = parser.parse_args()

    if args.mode == "train_gen":
        train_generator(args.model)

    elif args.mode == "train_det":
        train_detector(args.model)

    elif args.mode == "generate":
        run_generate(args.model, args.dataset, args.n)

    elif args.mode == "evaluate":
        run_evaluate(args.model, args.dataset)
