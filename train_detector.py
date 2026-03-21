import argparse
import os
import random
import yaml
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model.generator import WatermarkLogitsProcessor, load_generator
from model.models import LSTMDetector
from utils import token_to_bin, compute_z_score


def z_score_label(seq: list[int], processor: WatermarkLogitsProcessor, window_size: int, threshold: float) -> float:

    # compute z score for sequence
    # zero-pad initial tokens that lack full context (matches watermark processor behavior)
    # returns 1 if z > threshold, else 0

    n = len(seq)
    device = next(processor.embed_net.parameters()).device

    # build all n windows of length window_size, zero-padding for initial tokens
    windows = []
    for i in range(n):
        context = seq[max(0, i - (window_size - 1)):i]
        if len(context) < window_size - 1:
            context = [0] * (window_size - 1 - len(context)) + context
        windows.extend(context + [seq[i]])

    # convert all tokens to binary and embed in one batched pass
    with torch.no_grad():
        x = torch.stack([token_to_bin(t, processor.bit_number) for t in windows]).to(device)  # (n*w, bit_number)
        embeds = processor.embed_net(x)       # (n*w, 64)
        embeds = embeds.view(n, -1)           # (n, w*64)
        green_count = (torch.sigmoid(processor.ffn(embeds)).squeeze(-1) > 0.5).sum().item()

    z = compute_z_score(green_count, n)
    return 1.0 if z > threshold else 0.0


class DetectorDataset(Dataset):
    def __init__(self, num_samples: int, processor: WatermarkLogitsProcessor, vocab_size: int, bit_number: int, window_size: int, seq_len: int, threshold: float):
        self.bit_number = bit_number
        self.data = []

        # each sequence gets a random green_ratio in [0, 1]
        # the z-score of the resulting sequence determines the label
        # this gives the detector a richer training signal than binary watermarked/not
        for i in range(num_samples):
            green_ratio = random.random()
            seq = self._gen_with_ratio(processor, vocab_size, green_ratio, window_size, seq_len)
            label = z_score_label(seq, processor, window_size, threshold)
            self.data.append((seq, label))

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{num_samples}  green_ratio={green_ratio:.2f}  label={label:.0f}")

        random.shuffle(self.data)

    def _gen_with_ratio(self, processor: WatermarkLogitsProcessor, vocab_size: int, green_ratio: float, window_size: int, seq_len: int) -> list[int]:
        # generate a sequence where each token is green with probability green_ratio
        # start with w-1 random tokens as context (matching author's approach)
        seq    = [random.randint(0, vocab_size - 1) for _ in range(window_size - 1)]
        device = next(processor.embed_net.parameters()).device

        for _ in range(seq_len - (window_size - 1)):
            context    = seq[-(window_size - 1):]
            want_green = random.random() < green_ratio

            # evaluate 20 candidates — larger pool means higher chance of finding desired color
            # even if PRF marks only 20% of vocab green for this context, P(at least 1 in 20) = 98.8%
            n_cands = 20
            candidates = [random.randint(0, vocab_size - 1) for _ in range(n_cands)]
            with torch.no_grad():
                ctx_embeds  = processor.embed_net(
                    torch.stack([token_to_bin(t, processor.bit_number) for t in context]).to(device)
                )  # (w-1, 64)
                cand_embeds = processor.embed_net(
                    torch.stack([token_to_bin(t, processor.bit_number) for t in candidates]).to(device)
                )  # (n_cands, 64)
                windows     = torch.cat(
                    [ctx_embeds.unsqueeze(0).expand(n_cands, -1, -1), cand_embeds.unsqueeze(1)], dim=1
                ).view(n_cands, -1)  # (n_cands, w*64)
                green_flags = (torch.sigmoid(processor.ffn(windows).squeeze(-1)) > 0.5).tolist()

            chosen = next((c for c, g in zip(candidates, green_flags) if g == want_green), candidates[0])
            seq.append(chosen)

        return seq

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        seq, label = self.data[idx]
        # entire sequence's tokens as binary representation
        seq_binary = torch.stack([token_to_bin(t, self.bit_number) for t in seq])  # (seq_len, bit_number)
        label_t = torch.tensor(label, dtype=torch.float32)
        return seq_binary, label_t


def train(cfg: dict):
    name        = cfg["model"]["name"]
    bit_number  = cfg["model"]["bit_number"]
    vocab_size  = cfg["model"]["vocab_size"]
    wm          = cfg["watermark"]
    window_size = wm["window_size"]
    seq_len     = wm["seq_len"]
    det         = cfg["training"]["detector"]
    epochs      = det["epochs"]
    batch_size  = det["batch_size"]
    lr          = det["lr"]
    num_samples = det["num_samples"]
    label_threshold = det["label_threshold"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embed_net, ffn = load_generator(cfg, device)

    processor = WatermarkLogitsProcessor(
        embed_net, ffn,
        eos_token=cfg["model"]["eos_token"],
        bit_number=bit_number,
        window_size=window_size,
        delta=wm["delta"],
        top_k=wm["top_k"],
    )

    print("generating detector training data...")
    dataset = DetectorDataset(num_samples, processor, vocab_size, bit_number, window_size, seq_len, label_threshold)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print("done generating detector training data")

    # embed_net is frozen inside LSTMDetector, only LSTM + last fc are trained
    detector = LSTMDetector(embed_net).to(device)
    optimizer = torch.optim.Adam(
        [p for p in detector.parameters() if p.requires_grad], lr=lr
    )

    bce = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        total_loss = 0.0
        for seq_binary, label_t in loader:
            seq_binary, label_t = seq_binary.to(device), label_t.to(device)
            logit = detector(seq_binary).squeeze(-1)      # batch len, 1 val per batch

            # loss based off label generated by z-score btwn red (random seqs) and green (wm seqs)
            loss = bce(logit, label_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.3f}")

    out_dir = os.path.join(cfg["paths"]["output_dir"], name)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(detector.state_dict(), os.path.join(out_dir, "detector.pt"))
    print(f"saved detector.pt to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/gpt2.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    train(cfg)
