import torch

from config import MODELS, WINDOW_SIZE, Z_THRESHOLDS
from generator import WatermarkLogitsProcessor, load_generator
from models import LSTMDetector
from utils import token_to_bin, compute_z_score


def load_detector(model_name: str = "gpt2", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embed_net, ffn = load_generator(model_name, device)

    detector = LSTMDetector(embed_net).to(device)
    detector.load_state_dict(torch.load(f"detector_{model_name}.pt", map_location=device))
    detector.eval()

    # returns ffn too so zscore detection can reuse same processor
    return detector, embed_net, ffn


@torch.no_grad()
def detect(text: str, tokenizer, detector: LSTMDetector, embed_net, ffn, model_name: str = "gpt2") -> dict:
    cfg = MODELS[model_name]
    device = next(detector.parameters()).device
    # get tokens
    token_ids = tokenizer.encode(text)

    # LSTM (private, main detector for the paper method) 

    # turn entire text tokens into binary rep
    seq_bin_rep = torch.stack([token_to_bin(token, cfg.bit_number) for token in token_ids]).unsqueeze(0).to(device)
    # process through detector
    logit = detector(seq_bin_rep).squeeze()
    # get prob of being green/red 
    prob = torch.sigmoid(logit).item()

    #  z-score (public baseline to use as the key based comparison, not the actual method in paper)
    processor = WatermarkLogitsProcessor(embed_net, ffn, eos_token=cfg.eos_token, bit_number=cfg.bit_number)
    green_count = 0
    n = len(token_ids)
    for i, token_id in enumerate(token_ids):
        # get window size, calculate how many tokens are green v red
        context = token_ids[max(0, i - (WINDOW_SIZE - 1)):i]
        if len(context) < WINDOW_SIZE - 1:
            context = [0] * (WINDOW_SIZE - 1 - len(context)) + context
        if processor._is_green(context, token_id):
            green_count += 1

    # calc z-score use same ffn from generator to calculate per token green/red
    z = compute_z_score(green_count, n)
    threshold = Z_THRESHOLDS[model_name]

    return {
        "lstm_watermarked": prob > 0.5,
        "lstm_prob":        round(prob, 4),
        "z_score":          round(z, 4),
        "z_watermarked":    z > threshold,
        "green_count":      green_count,
        "num_tokens":       n,
    }


def evaluate(texts: list[str], labels: list[int], tokenizer, detector, embed_net, ffn, model_name: str = "gpt2"):
    # evaluates detector on list of texts and prints accuracy for both LSTM and z-score key method
    # 1 = watermark
    # 0 = not watermarked
    lstm_correct = 0
    z_correct = 0

    for text, label in zip(texts, labels):
        result = detect(text, tokenizer, detector, embed_net, ffn, model_name)
        if int(result["lstm_watermarked"]) == label:
            lstm_correct += 1
        if int(result["z_watermarked"]) == label:
            z_correct += 1

    n = len(texts)
    print(f"LSTM accuracy:    {lstm_correct}/{n}  ({100*lstm_correct/n:.1f}%)")
    print(f"Z-score accuracy: {z_correct}/{n}  ({100*z_correct/n:.1f}%)")
    return {"lstm_acc": lstm_correct / n, "z_acc": z_correct / n}
