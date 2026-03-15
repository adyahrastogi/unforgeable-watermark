import torch
import torch.nn as nn


class EmbeddingMLP(nn.Module):
    # maps binary token vector to 64 dim learned embedding
    # 5 layer mlp, relu between layers
    # learned during generator, frozen, and shared with detector

    def __init__(self, input_dim: int = 16, embed_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GeneratorFFN(nn.Module):
    # input: concatenated embeddings of window size of tokens
    # output: single logit
    # 3 linear layers

    def __init__(self, window_size: int = 5, embed_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * window_size, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, embed_dim * window_size)
        return self.net(x)  # (batch, 1)

 
class LSTMDetector(nn.Module):
    # detects watermarks in a token sequence from entire input
    # each token -> frozen EmbeddingMLP, then passed through lstm
    # default is 2 layers, but paper also mentions using 5 layers
    def __init__(self, embed_net: EmbeddingMLP, embed_dim: int = 64, hidden_dim: int = 128, num_layers=2):
        super().__init__()
        self.embed_net = embed_net
        for p in self.embed_net.parameters():
            p.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, 16). expects the raw binary token vectors for full sequence
        batch, seq_len, _ = x.shape
        # embed each token
        embeds = self.embed_net(x.view(batch * seq_len, -1))       # (batch*seq_len, 64)
        embeds = embeds.view(batch, seq_len, -1)                    # (batch, seq_len, 64)
        _, (h_n, _) = self.lstm(embeds)                            # h_n: (num_layers, batch, 128)
        logit = self.fc(h_n[-1])                                   # (batch, 1)
        return logit
