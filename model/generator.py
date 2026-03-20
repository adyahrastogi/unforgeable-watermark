import os
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from model.models import EmbeddingNet, GeneratorFFN
from utils import token_to_bin


class WatermarkLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        embed_net: EmbeddingNet,
        ffn: GeneratorFFN,
        eos_token: int,
        bit_number: int,
        window_size: int,
        delta: float,
        top_k: int,
    ):
        self.embed_net   = embed_net
        self.ffn         = ffn
        self.eos_token   = eos_token
        self.bit_number  = bit_number
        self.window_size = window_size
        self.delta       = delta
        self.top_k       = top_k
        self.device      = next(embed_net.parameters()).device
        self.cache       = {}  # (context_tuple + candidate) -> bool

        self.embed_net.eval()
        self.ffn.eval()

    @torch.no_grad()
    def _is_green(self, context: list[int], candidate: int) -> bool:
        # if we've already seen this exact window/candidate
        key = tuple(context) + (candidate,)
        if key in self.cache:
            return self.cache[key]

        window = context + [candidate]  # length == window_size

        # get the binary representation for every token in the window
        x = torch.stack([token_to_bin(t, self.bit_number) for t in window]).to(self.device)
        # get 64 dim embedding from mlp for each token
        embeds = self.embed_net(x)  # (w, 64)
        concat = embeds.view(1, -1)  # (1, w*64), concat all embeddings to feed to ffn
        logit = self.ffn(concat) # (1, 1)
        # if sigmoid > 0.5, it's watermarked, else, not (red)
        is_it_green = torch.sigmoid(logit).item() > 0.5

        self.cache[key] = is_it_green
        return is_it_green

    @torch.no_grad()
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores[:, self.eos_token] = -10000

        for b in range(input_ids.shape[0]):
            # last w-1 context tokens
            context = input_ids[b, -(self.window_size - 1):].tolist()

            # left pad with 0 if sequence too short
            if len(context) < self.window_size - 1:
                context = [0] * (self.window_size - 1 - len(context)) + context

            # get top k candidates that are most likely next
            _, top_k_ids = torch.topk(scores[b], self.top_k)
            for token_id in top_k_ids.tolist():
                if self._is_green(context, token_id):
                    scores[b, token_id] += self.delta
        # returns to the llm to pick the best word with the delta bias now
        return scores


def load_generator(cfg: dict, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    name       = cfg["model"]["name"]
    bit_number = cfg["model"]["bit_number"]
    window_size = cfg["watermark"]["window_size"]

    embed_net = EmbeddingNet(input_dim=bit_number).to(device)
    ffn       = GeneratorFFN(window_size=window_size).to(device)
    out_dir = os.path.join(cfg["paths"]["output_dir"], name)
    embed_net.load_state_dict(torch.load(os.path.join(out_dir, "embed_net.pt"),       map_location=device))
    ffn.load_state_dict(torch.load(      os.path.join(out_dir, "generator_ffn.pt"),   map_location=device))

    return embed_net, ffn


def generate(
    prompt: str,
    model,
    tokenizer,
    embed_net: EmbeddingNet,
    ffn: GeneratorFFN,
    cfg: dict,
    max_new_tokens: int = 200,
):
    wm   = cfg["watermark"]
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    processor = WatermarkLogitsProcessor(
        embed_net, ffn,
        eos_token=cfg["model"]["eos_token"],
        bit_number=cfg["model"]["bit_number"],
        window_size=wm["window_size"],
        delta=wm["delta"],
        top_k=wm["top_k"],
    )

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_k=wm["top_k"],
        logits_processor=LogitsProcessorList([processor]),
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
