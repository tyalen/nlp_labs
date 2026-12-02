import argparse
import re

MODEL_NAME = "google-bert/bert-base-multilingual-uncased"
MODEL_REVISION = "7cbf9a625e29989f6b9c6c2fa68234c304f7e38f"
SENTENCE = "Он [MASK] знал, что делает."
TARGET_WORDS = ("хорошо", "всегда")


def main():
    parser = argparse.ArgumentParser(description="Маскирование слов в русском тексте")
    parser.add_argument("--text", default=SENTENCE, help="Своё предложение с [MASK]")
    sentence = parser.parse_args().text.strip()
    if sentence.count("[MASK]") != 1:
        parser.error("В предложении должна быть ровно одна маска [MASK].")

    try:
        import torch
        from torch.nn import functional as F
        from transformers import BertForMaskedLM, BertTokenizer

        tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        model = BertForMaskedLM.from_pretrained(
            MODEL_NAME, revision=MODEL_REVISION, return_dict=True
        )
        model.eval()
    except (ImportError, OSError) as error:
        parser.exit(2, f"Ошибка загрузки BERT: {error}\n")

    inputs = tokenizer.encode_plus(sentence, return_tensors="pt")
    token_ids = inputs["input_ids"][0]
    mask_positions = torch.where(token_ids == tokenizer.mask_token_id)[0]
    if len(mask_positions) != 1:
        parser.error("После токенизации должна остаться одна маска.")

    with torch.inference_mode():
        output = model(**inputs)
        logits = output.logits
        probabilities = F.softmax(logits, dim=-1)
    mask_probabilities = probabilities[0, mask_positions.item()]

    russian_ids = [
        index for word, index in tokenizer.get_vocab().items()
        if re.fullmatch(r"[а-яё]+", word)
    ]
    scores, places = torch.topk(mask_probabilities[russian_ids], 10)
    top_ids = [russian_ids[place] for place in places.tolist()]
    top_words = [tokenizer.decode([token_id]) for token_id in top_ids]

    print(f"Предложение: {sentence}")
    print("\nДесять русских слов")
    for rank, (word, score) in enumerate(zip(top_words, scores.tolist()), start=1):
        print(f"{rank:2}. {word:<20} {score:8.3%}")

    print("\nПроверка заданной пары")
    for word in TARGET_WORDS:
        if word in top_words:
            rank = top_words.index(word) + 1
            print(f"«{word}» — {rank}-е место.")
        else:
            print(f"«{word}» — вне первой десятки.")


if __name__ == "__main__":
    main()
