import math
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_llm(cfg: dict):
    hf_name    = cfg["model"]["hf_name"]
    model_name = cfg["model"]["name"]
    local_path = os.path.join(cfg["paths"]["local_llm_dir"], model_name)

    if os.path.isdir(local_path):
        print(f"loading {model_name} from {local_path}")
        tokenizer = AutoTokenizer.from_pretrained(local_path)
        model     = AutoModelForCausalLM.from_pretrained(local_path, torch_dtype=torch.float32)
    else:
        print(f"{local_path} not found, downloading {hf_name}...")
        tokenizer = AutoTokenizer.from_pretrained(hf_name)
        model     = AutoModelForCausalLM.from_pretrained(hf_name, torch_dtype=torch.float32)
        os.makedirs(local_path, exist_ok=True)
        tokenizer.save_pretrained(local_path)
        model.save_pretrained(local_path)
        print(f"saved to {local_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)
    return model, tokenizer


# convert token into float tensor (shape defined by bits), with binary representation
def token_to_bin(token_id, bits=16):
    # get binary representation, iterate over str starting from idx 2 (skip '0b' in the beginning)
    binary = [int(d) for d in str(bin(token_id))[2:]]
    binary = [0] * (bits - len(binary)) + binary  # left pad until reaches bits len
    return torch.tensor(binary, dtype=torch.float32)

# compute z-score
def compute_z_score(green_count, t, g=0.5):
    # t = total tokens
    # g = gamma, hardcoded at 0.5 (50/50 green/red split from paired training)
    sigma = 0.01 # variance in actual generator, TODO: figure out actual value
    expected = g * t
    denom = math.sqrt(g * (1 - g) * t + sigma**2 * t)
    if denom == 0:
        return 0.0
    return (green_count - expected) / denom
