# unforgeable-watermark
Reproduction of: An Unforgeable Publicly Verifiable Watermark for Large Language Models (ICLR '24).

[Arxiv link to paper](https://arxiv.org/pdf/2307.16230)


Usage:

Default config is `config/gpt2.yaml`.
Use `--config <path>` to change the LLM (e.g. `--config config/qwen3.5.yaml`).

Default benchmark is `c4`, use `--dataset dbpedia` to test on dbpedia instead of c4.
Use the `--n <number of benchmark texts to test on>`

Edit `config/gpt2.yaml` or `config/qwen.yaml` to change hyperparameters and training settings.
Training the watermark generator:

  `python train_generator.py`

Training the watermark detector:

  `python train_detector.py`

Generating real text with the specified model with the watermark (100 samples), using specified dataset as the prompt and non-watermarked text:

  `python generate.py --dataset c4 --n 100`

Evaluate results on generated dataset of watermarked + original (non-watermarked) text:

  `python evaluate.py --dataset c4`

## Results

GPT2
| Metric   | LSTM   | Z-score |
|----------|--------|---------|
| Accuracy | 99.0%  | 99.0%   |
| FPR      | 1.0%   | 1.0%    |
| FNR      | 1.0%   | 0.0%    |
| F1       | 0.9900 | 0.9950  |

Qwen3.5

| Metric   | LSTM   | Z-score |
|----------|--------|---------|
| Accuracy | 87.0%  | 98.5%   |
| FPR      | 26.0%  | 2.0%     |
| FNR      | 0.0%   | 1.0%    |
| F1       | 0.8850 | 0.9850   |
