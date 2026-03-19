import argparse
import json

from config import MODELS, DATASET_PATHS, GENERATED_PATH
from utils import load_llm
from model.detector import load_detector, evaluate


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
    parser.add_argument("--model",   default="gpt2", choices=list(MODELS.keys()))
    parser.add_argument("--dataset", default="c4",   choices=list(DATASET_PATHS.keys()))
    args = parser.parse_args()

    run_evaluate(args.model, args.dataset)
