# Простейший LLM на чистом numpy

Тот же подход, что и в [MLP](https://github.com/amolofeev/MLP): без фреймворков
и autograd — только numpy, ручной forward и backward, маленькая модель,
наглядный пример обучения.

Это байтовый GPT (char-level language model): предсказывает следующий байт
по предыдущим `ctx_len` байтам. Токенизатор — просто UTF-8 байты (vocab 256),
поэтому текст на любом языке работает без отдельного словаря.

## Что внутри

- `llm.py` — модель (аналог `perceptron.py`): эмбеддинги, causal self-attention,
  LayerNorm, MLP, residual-связи, softmax + cross-entropy, ручной backprop, Adam,
  генерация, сохранение/загрузка.
- `tiny.py` — крошечный пример (аналог `xor.py`): модель запоминает четверостишие
  Пушкина и воспроизводит его.
- `train.py` — обучение на тексте (аналог `mnist.py`): по умолчанию
  `data/tinyshakespeare.txt`, ~4 минуты на CPU, затем генерация и сохранение модели.
- `sample.py` — генерация по сохранённой модели.

## Архитектура

```text
tokens -> tok_emb + pos_emb
  -> [ LayerNorm -> multi-head causal attention -> + residual
       LayerNorm -> Linear -> ReLU -> Linear -> + residual ] x n_layers
  -> LayerNorm -> Linear -> logits (vocab_size)
```

Все градиенты выведены и написаны вручную (проверены конечными разностями).
Веса инициализируются нормальным распределением, Adam с обрезкой нормы
градиента (`clip=1.0`).

## Запуск

```bash
pip install -r requirements.txt

# быстрый sanity-check (~30 сек): выучит и воспроизведёт стихотворение
python tiny.py

# обучение на корпусе
python train.py --steps 2000 --d-model 64 --n-layers 2

# генерация по сохранённой модели (llm.npz)
python sample.py --prompt "ROMEO:" --tokens 300 --temperature 0.8
```

Полезные флаги `train.py`: `--data`, `--limit N` (обрезать корпус),
`--steps`, `--batch-size`, `--lr`, `--ctx-len`, `--d-model`, `--n-heads`,
`--n-layers`, `--d-ff`, `--lr-min` + `--warmup` (косинусное затухание lr),
`--prompt`, `--max-new`, `--temperature`, `--save`.

По умолчанию модель ~137k параметров, контекст 64 байта, 2 слоя,
4 головы. `temperature=0` — жадная генерация, `>0` — сэмплирование.

## Датасеты

Датасеты, веса (`*.npz`) и логи (`*.log`) в репозиторий не коммитятся —
положи их в `data/` локально.

`data/tinyshakespeare.txt` — публичные тексты Шекспира (стандартный
char-level бенчмарк, 1.1 МБ):

```bash
mkdir -p data
curl -sL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o data/tinyshakespeare.txt
```

Любую книгу в PDF можно сконвертировать в текст и учить на нём:

```bash
pdftotext -enc UTF-8 book.pdf data/book.txt
python train.py --data data/book.txt
```
