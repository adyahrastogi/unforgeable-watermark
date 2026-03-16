import math
import torch

# convert token into float tensor (shape defined by bits), with binary representation
def token_to_bin(token_id, bits=16):
    # get binary representation, iterate over str starting from idx 2 (skip '0b' in the beginning)
    binary = [int(d) for d in str(bin(token_id))[2:]]
    binary = [0] * (bits - len(binary)) + binary  # left pad until reaches bits len
    return torch.tensor(binary, dtype=torch.float32)

# compute z-score
def compute_z_score(green_count, t, g=0.5):
    # t = total tokens
    # g = gamma, proportion of watermarked tokens, default 50%
    sigma = 0.01 # variance in actual generator, TODO: figure out actual value
    expected = g * t
    denom = math.sqrt(g * (1 - g) * t + sigma**2 * t)
    if denom == 0:
        return 0.0
    return (green_count - expected) / denom