# unforgeable-watermark
Reproduction of: An Unforgeable Publicly Verifiable Watermark for Large Language Models (ICLR '24). 

[Arxiv link to paper](https://arxiv.org/pdf/2307.16230)


Usage:

Default model is `gpt2`. 
Use `--model <qwen or gpt2>` to change the LLM.

Default benchmark is `c4`, use `--dataset dbpedia` to test on dbpedia instead of c4. 
Use the `--n <number of benchmark texts to test on>`

Navigate to `config.py` to add model support and change any hyperparameters and amount of detector training data.
Training the watermark generator:

  `python main.py --mode train_gen`

Training the watermark detector on gpt2:

  `python main.py --mode train_det `

Generating real text with the specified model with the watermark (100 samples), using specified dataset as the prompt and non-watermarked text:

  `python main.py --mode generate --dataset c4 --n 100`

Evaluate results on generated dataset of watermarked + original (non-watermarked) text:

  `python main.py --mode evaluate --dataset c4`