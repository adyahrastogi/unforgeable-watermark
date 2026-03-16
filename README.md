# unforgeable-watermark
Reproduction of: An Unforgeable Publicly Verifiable Watermark for Large Language Models (ICLR '24). 

[Arxiv link to paper](https://arxiv.org/pdf/2307.16230)


  python main.py --mode train_gen  --model gpt2
  python main.py --mode train_det  --model gpt2
  python main.py --mode generate   --model gpt2 --dataset c4 --n 100
  python main.py --mode evaluate   --model gpt2 --dataset c4