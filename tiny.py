"""Крошечный LLM, который запоминает короткий текст (аналог xor.py для MLP)."""
import numpy as np

from llm import LLM, encode, decode

TEXT = (
    'У лукоморья дуб зелёный;\n'
    'Златая цепь на дубе том:\n'
    'И днём и ночью кот учёный\n'
    'Всё ходит по цепи кругом;\n'
)

# Повторяем, чтобы у модели было достаточно примеров и «бесконечный» контекст.
data = encode(TEXT * 8)

model = LLM(
    vocab_size=256,
    ctx_len=48,
    d_model=48,
    n_heads=4,
    n_layers=1,
    d_ff=128,
    seed=0,
)
print(model)

losses = model.train(data, steps=1200, batch_size=16, lr=5e-3, verbose=200, seed=0)

print('\n--- результат ---')
prompt = 'У лукоморья'
out = model.generate(encode(prompt), n_tokens=220, temperature=0.3, seed=0)
print(decode(out))
print(f'\nLoss: {losses[0]:.4f} -> {losses[-1]:.4f}')
