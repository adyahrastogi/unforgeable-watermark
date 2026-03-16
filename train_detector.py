import argparse
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import MODELS, WINDOW_SIZE, Z_THRESHOLDS, DET_NUM_SAMPLES, DET_EPOCHS, DET_BATCH_SIZE, DET_LR
from generator import WatermarkLogitsProcessor, load_generator
from models import LSTMDetector
from utils import token_to_bin, compute_z_score

SEQ_LEN = 200  # tokens per training sequence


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
        half = num_samples // 2
        self.bit_number = bit_number
        self.data = []


        for _ in range(half):
            # generate watermarked words for half of seq, assign label as watermarked
            seq = self._gen_watermarked(processor, vocab_size)
            label = z_score_label(seq, processor, threshold)
            self.data.append((seq, label))

        # non watermarked tokens are uniformly random token ids
        for _ in range(num_samples - half):
            seq = [random.randint(0, vocab_size - 1) for _ in range(SEQ_LEN)]
            label = z_score_label(seq, processor, threshold)
            self.data.append((seq, label))

        # shuffle the red and green tokens, the data doesn't need to make sense to a human
        # actually best that it is not real data, so the detector learns to classify based on watermark 
        # pattern, not the actual semantics and any mappings from green tokens to watermarked
        # or learn the semantics of a specific llm since we want this to generalize to many llm
        random.shuffle(self.data)

    def _gen_watermarked(self, processor: WatermarkLogitsProcessor, vocab_size: int) -> list[int]:
        seq = []
        for _ in range(SEQ_LEN):
            context = seq[-(WINDOW_SIZE - 1):]
            # pad the context
            if len(context) < WINDOW_SIZE - 1:
                context = [0] * (WINDOW_SIZE - 1 - len(context)) + context

            # randomly pick a token from the entire vocab
            # check if that token is green in the window
            # if not, try again, until we get a green word
            # then pass back the watermarked candidate
            # should take ~2 tries on avg
            for _ in range(50):
                candidate = random.randint(0, vocab_size - 1)
                if processor._is_green(context, candidate):
                    seq.append(candidate)
                    break
            # absolute fallback if all 50 fail.. just take random word, zscore will still be able to determine 
            # if red/green based on other words in seq
            else:
                seq.append(random.randint(0, vocab_size - 1))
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
    threshold = Z_THRESHOLDS[model_name]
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