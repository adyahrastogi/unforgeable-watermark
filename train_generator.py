import argparse
import os
import random
import yaml
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model.models import EmbeddingNet, GeneratorFFN
from utils import token_to_bin


class GeneratorDataset(Dataset):
    def __init__(self, num_samples: int, vocab_size: int, bit_number: int, window_size: int):
        # num_samples = number of pairs; each pair shares a context but differs in candidate token
        # one candidate is labeled green (1), the other red (0) — hardcodes gamma to 0.5
        self.bit_number = bit_number
        self.data = []
        for _ in range(num_samples):
            context = [random.randint(0, vocab_size - 1) for _ in range(window_size - 1)]
            cand_green = random.randint(0, vocab_size - 1)
            cand_red = random.randint(0, vocab_size - 1)
            while cand_red == cand_green:
                cand_red = random.randint(0, vocab_size - 1)
            self.data.append((context + [cand_green], 1.0))
            self.data.append((context + [cand_red],   0.0))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        window, label = self.data[idx]
        w_bin_vec = torch.stack([token_to_bin(t, self.bit_number) for t in window])  # (w, bit_number)
        labels = torch.tensor(label, dtype=torch.float32)
        return w_bin_vec, labels


def train(cfg: dict):
    name        = cfg["model"]["name"]
    bit_number  = cfg["model"]["bit_number"]
    vocab_size  = cfg["model"]["vocab_size"]
    window_size = cfg["watermark"]["window_size"]
    gen         = cfg["training"]["generator"]
    epochs      = gen["epochs"]
    batch_size  = gen["batch_size"]
    lr          = gen["lr"]
    num_samples = gen["num_samples"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embed_net = EmbeddingNet(input_dim=bit_number).to(device)
    ffn = GeneratorFFN(window_size=window_size).to(device)

    optimizer = torch.optim.Adam(
        list(embed_net.parameters()) + list(ffn.parameters()), lr=lr
    )
    bce = nn.BCEWithLogitsLoss()

    # create train dataset (paper did 5k samples)
    dataset = GeneratorDataset(num_samples, vocab_size, bit_number, window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0.0
        for w_bit_vecs, labels in loader:
            w_bit_vecs, labels = w_bit_vecs.to(device), labels.to(device)   # w_bit_vecs is (batch, w, bit_number)
            batch = w_bit_vecs.shape[0]

            embeds = embed_net(w_bit_vecs.view(batch * window_size, bit_number))  # (batch*w, 64)
            embeds = embeds.view(batch, -1)  # (batch, w*64), get all of the embeddings
            logit = ffn(embeds).squeeze(-1)  # (batch,), send all embeddings concat through ffn. output single number

            # bce loss backprops through ffn and embed_net together
            # calc loss using true label for (context, candidate) and what model thought
            loss = bce(logit, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.3f}")

    out_dir = os.path.join(cfg["paths"]["output_dir"], name)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(embed_net.state_dict(), os.path.join(out_dir, "embed_net.pt"))
    torch.save(ffn.state_dict(),       os.path.join(out_dir, "generator_ffn.pt"))
    print(f"saved embed_net.pt and generator_ffn.pt to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/gpt2.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    train(cfg)
