import argparse
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import MODELS, WINDOW_SIZE, Z_THRESHOLDS, DET_LABEL_THRESHOLD, DET_NUM_SAMPLES, DET_EPOCHS, DET_BATCH_SIZE, DET_LR, SEQ_LEN
from model.generator import WatermarkLogitsProcessor, load_generator
from model.models import LSTMDetector
from utils import token_to_bin, compute_z_score


def z_score_label(seq: list[int], processor: WatermarkLogitsProcessor, threshold: float) -> float:

    # compute z score for sequence
    # cyclic document method from paper:  for the first w-1 tokens that lack full context, 
    # wrap around and use the tail of the sequence as context
    # returns 1 if z > threshold, else 0

    n = len(seq)
    green_count = 0
    for i in range(n):
        # cyclic context: index backwards, wrap around seq
        context = [seq[(i - (WINDOW_SIZE - 1) + j) % n] for j in range(WINDOW_SIZE - 1)]
        
        if processor._is_green(context, seq[i]):
            green_count += 1

    z = compute_z_score(green_count, n)
    return 1.0 if z > threshold else 0.0


class DetectorDataset(Dataset):
    def __init__(self, num_samples: int, processor: WatermarkLogitsProcessor, vocab_size: int, bit_number: int, threshold: float):
        self.bit_number = bit_number
        self.data = []

        # each sequence gets a random green_ratio in [0, 1]
        # the z-score of the resulting sequence determines the label
        # this gives the detector a richer training signal than binary watermarked/not
        for i in range(num_samples):
            green_ratio = random.random()
            seq = self._gen_with_ratio(processor, vocab_size, green_ratio)
            label = z_score_label(seq, processor, threshold)
            self.data.append((seq, label))

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{num_samples}  green_ratio={green_ratio:.2f}  label={label:.0f}")

        random.shuffle(self.data)

    def _gen_with_ratio(self, processor: WatermarkLogitsProcessor, vocab_size: int, green_ratio: float) -> list[int]:
        # generate a sequence where each token is green with probability green_ratio
        # start with w-1 random tokens as context (matching author's approach)
        seq    = [random.randint(0, vocab_size - 1) for _ in range(WINDOW_SIZE - 1)]
        device = next(processor.embed_net.parameters()).device

        for _ in range(SEQ_LEN - (WINDOW_SIZE - 1)):
            context    = seq[-(WINDOW_SIZE - 1):]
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


def train(model_name: str = "gpt2"):
    cfg = MODELS[model_name]
    threshold = DET_LABEL_THRESHOLD
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embed_net, ffn = load_generator(model_name, device)

    processor = WatermarkLogitsProcessor(
        embed_net, ffn,
        eos_token=cfg.eos_token,
        bit_number=cfg.bit_number,
    )

    print("generating detector training data...")
    dataset = DetectorDataset(DET_NUM_SAMPLES, processor, cfg.vocab_size, cfg.bit_number, threshold)
    loader = DataLoader(dataset, batch_size=DET_BATCH_SIZE, shuffle=True)
    print("done generating detector training data")

    # embed_net is frozen inside LSTMDetector, only LSTM + last fc are trained
    detector = LSTMDetector(embed_net).to(device)
    optimizer = torch.optim.Adam(
        [p for p in detector.parameters() if p.requires_grad], lr=DET_LR
    )

    bce = nn.BCEWithLogitsLoss()

    for epoch in range(DET_EPOCHS):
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
            print(f"epoch {epoch+1}/{DET_EPOCHS}  loss={total_loss/len(loader):.3f}")

    torch.save(detector.state_dict(), f"detector_{model_name}.pt")
    print(f"saved detector_{model_name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", choices=list(MODELS.keys()))
    args = parser.parse_args()
    train(args.model)