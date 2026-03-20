import os
import torch

from model.generator import WatermarkLogitsProcessor, load_generator
from model.models import LSTMDetector
from utils import token_to_bin, compute_z_score


def load_detector(cfg: dict, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embed_net, ffn = load_generator(cfg, device)

    name = cfg["model"]["name"]
    detector = LSTMDetector(embed_net).to(device)
    out_dir = os.path.join(cfg["paths"]["output_dir"], name)
    detector.load_state_dict(torch.load(os.path.join(out_dir, "detector.pt"), map_location=device))
    detector.eval()

    # returns ffn too so zscore detection can reuse same processor
    return detector, embed_net, ffn


@torch.no_grad()
def detect(text: str, tokenizer, detector: LSTMDetector, embed_net, ffn, cfg: dict) -> dict:
    wm = cfg["watermark"]
    window_size = wm["window_size"]
    device = next(detector.parameters()).device
    # get tokens
    token_ids = tokenizer.encode(text)

    # LSTM (private, main detector for the paper method)

    # turn entire text tokens into binary rep
    seq_bin_rep = torch.stack([token_to_bin(token, cfg["model"]["bit_number"]) for token in token_ids]).unsqueeze(0).to(device)
    # process through detector
    logit = detector(seq_bin_rep).squeeze()
    # get prob of being green/red
    prob = torch.sigmoid(logit).item()

    #  z-score (public baseline to use as the key based comparison, not the actual method in paper)
    processor = WatermarkLogitsProcessor(
        embed_net, ffn,
        eos_token=cfg["model"]["eos_token"],
        bit_number=cfg["model"]["bit_number"],
        window_size=window_size,
        delta=wm["delta"],
        top_k=wm["top_k"],
    )
    green_count = 0
    n = len(token_ids)
    for i, token_id in enumerate(token_ids):
        # get window size, calculate how many tokens are green v red
        context = token_ids[max(0, i - (window_size - 1)):i]
        if len(context) < window_size - 1:
            context = [0] * (window_size - 1 - len(context)) + context
        if processor._is_green(context, token_id):
            green_count += 1

    # calc z-score use same ffn from generator to calculate per token green/red
    z = compute_z_score(green_count, n)
    threshold = cfg["model"]["z_threshold"]

    return {
        "lstm_watermarked": prob > 0.5,
        "lstm_prob":        round(prob, 4),
        "z_score":          round(z, 4),
        "z_watermarked":    z > threshold,
        "green_count":      green_count,
        "num_tokens":       n,
    }


def _metrics(tp, tn, fp, fn, n):
    accuracy = (tp + tn) / n
    fpr      = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # false positive rate: predicted wm but wasn't
    fnr      = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # false negative rate: missed real watermark
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # same as TPR
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, fpr, fnr, f1


def evaluate(texts: list[str], labels: list[int], tokenizer, detector, embed_net, ffn, cfg: dict):
    # evaluates detector on list of texts and prints accuracy for both LSTM and z-score key method
    # 1 = watermark, 0 = not watermarked
    lstm_tp = lstm_tn = lstm_fp = lstm_fn = 0
    z_tp    = z_tn    = z_fp    = z_fn    = 0

    for text, label in zip(texts, labels):
        result = detect(text, tokenizer, detector, embed_net, ffn, cfg)

        # LSTM
        if result["lstm_watermarked"] and label == 1:     lstm_tp += 1
        elif not result["lstm_watermarked"] and label == 0: lstm_tn += 1
        elif result["lstm_watermarked"] and label == 0:    lstm_fp += 1
        else:                                               lstm_fn += 1

        # z-score
        if result["z_watermarked"] and label == 1:       z_tp += 1
        elif not result["z_watermarked"] and label == 0: z_tn += 1
        elif result["z_watermarked"] and label == 0:     z_fp += 1
        else:                                             z_fn += 1

    n = len(texts)
    lstm_acc, lstm_fpr, lstm_fnr, lstm_f1 = _metrics(lstm_tp, lstm_tn, lstm_fp, lstm_fn, n)
    z_acc,    z_fpr,    z_fnr,    z_f1    = _metrics(z_tp,    z_tn,    z_fp,    z_fn,    n)

    print(f"{'':20} {'LSTM':>10} {'Z-score':>10}")
    print(f"{'Accuracy':20} {lstm_acc:>10.1%} {z_acc:>10.1%}")
    print(f"{'FPR':20} {lstm_fpr:>10.1%} {z_fpr:>10.1%}")
    print(f"{'FNR':20} {lstm_fnr:>10.1%} {z_fnr:>10.1%}")
    print(f"{'F1':20} {lstm_f1:>10.4f} {z_f1:>10.4f}")

    return {
        "lstm": {"acc": lstm_acc, "fpr": lstm_fpr, "fnr": lstm_fnr, "f1": lstm_f1},
        "z":    {"acc": z_acc,    "fpr": z_fpr,    "fnr": z_fnr,    "f1": z_f1},
    }
