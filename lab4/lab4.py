import argparse
import re
from pathlib import Path

import torch
from pymorphy3 import MorphAnalyzer
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "ai-forever/rugpt3small_based_on_gpt2"
TARGET_WORDS = ("индейка", "шампиньоны")
PROMPT = (
    "Жюльен с птицей, сливками и свежими грибами.\n\n"
    "Продукты:\n"
    "1. Птица: курица, утка, гусь или"
)
MAX_NEW_TOKENS = 85
RUSSIAN_WORD = re.compile(r"\b[а-яё]+\b", re.IGNORECASE)


def check_prompt(prompt):
    """Проверяем, нет ли в промпте форм искомых слов."""
    morph = MorphAnalyzer()
    target_lemmas = {morph.parse(word)[0].normal_form for word in TARGET_WORDS}
    for word in RUSSIAN_WORD.findall(prompt):
        if any(analysis.normal_form in target_lemmas for analysis in morph.parse(word)):
            raise ValueError(f"В промпте есть запрещённая словоформа «{word}».")


def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[1]
    if prompt_length + MAX_NEW_TOKENS > model.config.max_position_embeddings:
        raise ValueError("Промпт вместе с продолжением превышает контекст модели.")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Первые токены результата принадлежат промпту. Берём текст после них.
    new_tokens = output[0, prompt_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def find_pair(prompt, continuation):
    # Ищем с границы промпта, чтобы не засчитать слово, начатое до неё.
    words = RUSSIAN_WORD.findall(prompt + continuation, len(prompt))
    words = [word.lower() for word in words]
    first, second = TARGET_WORDS
    try:
        first_index = words.index(first)
        second_index = words.index(second, first_index + 1)
    except ValueError:
        return None
    return first_index + 1, second_index + 1


def main():
    parser = argparse.ArgumentParser(description="Генерация текста с RuGPT3Small")
    parser.add_argument("--prompt", default=PROMPT, help="Начало текста")
    parser.add_argument("--model-dir", help="Папка со скачанной моделью")
    args = parser.parse_args()
    prompt = args.prompt
    if not prompt.strip():
        raise ValueError("Промпт должен содержать текст.")
    check_prompt(prompt)

    local_model = Path(__file__).resolve().parents[1] / "nlp04-model"
    source = args.model_dir or MODEL_ID
    if not args.model_dir and (local_model / "model.safetensors").is_file():
        source = str(local_model)

    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(
        source, revision="refs/pr/1" if source == MODEL_ID else None, use_safetensors=True
    ).eval()

    print(f"Промпт\n{prompt}\n", flush=True)
    continuation = generate(model, tokenizer, prompt)
    print(f"Сгенерированное продолжение\n{continuation}\n")

    positions = find_pair(prompt, continuation)
    if positions is None:
        print("Пара в нужном порядке не найдена.")
        return 1

    first, second = TARGET_WORDS
    print(f"Найдены «{first}» → «{second}». Позиции слов: {positions[0]} и {positions[1]}.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as error:
        raise SystemExit(str(error)) from None
