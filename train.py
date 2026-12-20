"""Обучение простейшего LLM на тексте (аналог mnist.py для MLP).

    python train.py
    python train.py --steps 3000 --d-model 96 --n-layers 2
"""
import argparse
import time

import numpy as np

from llm import LLM, encode, decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/tinyshakespeare.txt')
    ap.add_argument('--limit', type=int, default=0, help='взять только первые N байт')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--lr-min', type=float, default=None,
                    help='конечный lr для косинусного затухания (по умолчанию = --lr)')
    ap.add_argument('--warmup', type=int, default=0)
    ap.add_argument('--ctx-len', type=int, default=64)
    ap.add_argument('--d-model', type=int, default=64)
    ap.add_argument('--n-heads', type=int, default=4)
    ap.add_argument('--n-layers', type=int, default=2)
    ap.add_argument('--d-ff', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--verbose', type=int, default=100)
    ap.add_argument('--prompt', default='ROMEO:')
    ap.add_argument('--max-new', type=int, default=300)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--save', default='llm.npz')
    args = ap.parse_args()

    with open(args.data, 'r', encoding='utf-8') as f:
        text = f.read()
    if args.limit:
        text = text[:args.limit]
    data = encode(text)
    print(f'Corpus: {len(text)} chars, {len(data)} bytes')

    model = LLM(
        vocab_size=256,
        ctx_len=args.ctx_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        seed=args.seed,
    )
    print(model)

    t0 = time.time()
    losses = model.train(
        data,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        verbose=args.verbose,
        seed=args.seed,
        lr_min=args.lr_min,
        warmup=args.warmup,
    )
    print(f'Trained in {time.time() - t0:.1f}s, loss {losses[0]:.4f} -> {losses[-1]:.4f}')

    out = model.generate(encode(args.prompt), n_tokens=args.max_new,
                         temperature=args.temperature, seed=args.seed)
    print(f'--- {args.prompt!r} + {args.max_new} bytes ---')
    print(decode(out))

    if args.save:
        model.save(args.save)
        print(f'Saved model to {args.save}')


if __name__ == '__main__':
    main()
