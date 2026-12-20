"""Генерация текста обученной моделью (аналог запуска mnist.py после train)."""
import argparse

from llm import LLM, encode, decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llm.npz')
    ap.add_argument('--prompt', default='ROMEO:')
    ap.add_argument('--tokens', type=int, default=300)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    model = LLM.load(args.model)
    out = model.generate(encode(args.prompt), n_tokens=args.tokens,
                         temperature=args.temperature, seed=args.seed)
    print(decode(out))


if __name__ == '__main__':
    main()
