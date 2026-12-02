import argparse
from pathlib import Path

import gensim

TARGET_WORDS = ("холст", "масло")
NOUN = "_NOUN"
CANDIDATES = 20


def nearest_nouns(model, positive, negative=None, count=10):
    requested = min(count * 2, len(model))
    while True:
        results = model.most_similar(positive=positive, negative=negative, topn=requested)
        nouns = [(key, score) for key, score in results if key.endswith(NOUN)]
        if len(nouns) >= count or requested == len(model):
            return nouns[:count]
        requested = min(requested * 2, len(model))


def find_formula(model, targets, count):
    candidates = []
    for target in targets:
        neighbors = nearest_nouns(model, [target], count=count + 1)
        words = [key for key, _ in neighbors if key not in targets][:count]
        candidates.append(words)

    for left in candidates[0]:
        for right in candidates[1]:
            if left == right:
                continue
            positive = [left, right]
            for subtract, _ in nearest_nouns(model, positive, count=count):
                if subtract in targets:
                    continue
                top = nearest_nouns(model, positive, [subtract])
                top_words = [key for key, _ in top]
                if len(top) == 10 and all(word in top_words for word in targets):
                    return (left, right, subtract), top

    return (), []


def main():
    parser = argparse.ArgumentParser(description="Подбор формулы для двух существительных")
    parser.add_argument("words", nargs="*", default=TARGET_WORDS)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("cbow.txt"))
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    args = parser.parse_args()
    words = [word.lower() for word in args.words]
    if len(words) != 2 or words[0] == words[1]:
        parser.error("Нужно указать два разных существительных.")
    if args.candidates < 2:
        parser.error("Укажи хотя бы двух кандидатов.")
    if not args.model.is_file():
        parser.error(f"Модель не найдена: {args.model}")

    model = gensim.models.KeyedVectors.load_word2vec_format(args.model, binary=False)
    targets = [word + NOUN for word in words]
    missing = [key.removesuffix(NOUN) for key in targets if key not in model]
    if missing:
        parser.error("В модели нет существительных: " + ", ".join(missing))

    _, top = find_formula(model, targets, args.candidates)
    if not top:
        raise SystemExit("В проверенных комбинациях оба слова в одну десятку не попали.")

    print("Десять ближайших существительных")
    places = {}
    for place, (key, score) in enumerate(top, start=1):
        places[key] = place
        print(f"{place:2}. {key.removesuffix(NOUN):<16} {score:.6f}")
    print("\nПроверка заданной пары")
    for key in targets:
        print(f"«{key.removesuffix(NOUN)}» — {places[key]}-е место.")


if __name__ == "__main__":
    main()
