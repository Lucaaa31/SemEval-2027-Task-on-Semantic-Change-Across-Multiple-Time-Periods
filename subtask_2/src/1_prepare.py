import argparse
import json
from pathlib import Path

from data import COMPETITION_DIR, LANGUAGES, WORD_INFO_DIR, find_languages, load_usages, load_word_info
from openrouter import Stopped, ask, check_setup


def word_prompt(language, usages):
    word = usages[0].word
    examples = usages[:: max(1, len(usages) // 10)][:10]
    sentences = "\n".join(f"- {usage.marked_sentence}" for usage in examples)
    return (
        f'Definition of one meaning of the {language} word "{word}":\n{usages[0].definition}\n\n'
        f"Some sentences with the word, in any of its meanings:\n{sentences}\n\n"
        "1. Translate the definition into English. Keep every detail.\n"
        f'2. List the other meanings that "{word}" can have in {language}, including old ones, as the same part '
        "of speech as in the sentences. Use the sentences and what you know about the language. Leave out meanings "
        "that are the same as the definition, and do not repeat a meaning. Write at most 6 short definitions in English.\n\n"
        'Answer only with JSON: {"english": "...", "meanings": ["...", "..."]}'
    )


def read_answer(answer):
    return {"english": answer["english"].strip(), "meanings": [meaning.strip() for meaning in answer["meanings"]][:6]}


def main():
    parser = argparse.ArgumentParser(description="Translate each definition and list the word's other meanings")
    parser.add_argument("--input", type=Path, default=COMPETITION_DIR, help="folder with SV/, EN/, ...")
    parser.add_argument("--model", default="z-ai/glm-5.3:free", help="a free model on OpenRouter")
    args = parser.parse_args()
    check_setup(parser, args.model)

    WORD_INFO_DIR.mkdir(exist_ok=True)
    for language_dir in find_languages(args.input):
        info = load_word_info(language_dir.name)
        path = WORD_INFO_DIR / f"{language_dir.name}.json"
        by_word = {}
        for usage in load_usages(language_dir):
            if usage.word not in info:
                by_word.setdefault(usage.word, []).append(usage)

        for word, usages in by_word.items():
            question = word_prompt(LANGUAGES[language_dir.name], usages)
            try:
                answer = ask(args.model, question, "low", read_answer)
            except Stopped as error:
                raise SystemExit(f"Stopped at {word}: {error}\nRun it again later to continue.")
            info[word] = {"model": args.model, **answer}
            path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"  {language_dir.name} {word}")


if __name__ == "__main__":
    main()
