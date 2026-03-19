import argparse
import json
import yaml

from utils import load_llm
from model.detector import load_detector, evaluate


def run_evaluate(cfg: dict, dataset: str):
    name    = cfg["model"]["name"]
    in_path = cfg["paths"]["generated_path"].format(dataset=dataset, model=name)
    print(f"loading generated texts from {in_path}...")

    texts, labels = [], []
    with open(in_path) as f:
        for line in f:
            entry = json.loads(line)
            texts.append(entry["text"])
            labels.append(1 if entry["watermarked"] else 0)

    _, tokenizer = load_llm(cfg)
    detector, embed_net, ffn = load_detector(cfg)

    print(f"\nevaluating on {dataset} ({len(texts)} texts)...")
    evaluate(texts, labels, tokenizer, detector, embed_net, ffn, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config/gpt2.yaml")
    parser.add_argument("--dataset", default="c4")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    run_evaluate(cfg, args.dataset)
