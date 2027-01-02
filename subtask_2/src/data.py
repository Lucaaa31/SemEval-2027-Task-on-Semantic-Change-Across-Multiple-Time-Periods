import json
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
COMPETITION_DIR = PROJECT_DIR.parent / "competition"
WORD_INFO_DIR = PROJECT_DIR / "word_info"
LANGUAGES = {"SV": "Swedish", "EN": "English", "IT": "Italian", "ES": "Spanish", "NL": "Dutch", "RU": "Russian"}


@dataclass
class Usage:
    word: str
    sentence_id: str
    sentence: str
    start: int
    end: int
    year: str
    definition: str
    english_definition: str
    other_meanings: list

    @property
    def marked_sentence(self):
        before = self.sentence[: self.start]
        target = self.sentence[self.start : self.end]
        after = self.sentence[self.end :]
        return f"{before}<target>{target}</target>{after}"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_languages(input_dir):
    return [
        folder
        for folder in sorted(Path(input_dir).iterdir())
        if (folder / "usages.jsonl").is_file() and (folder / "definitions.jsonl").is_file()
    ]


def load_word_info(language):
    path = WORD_INFO_DIR / f"{language}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_usages(language_dir):
    info = load_word_info(Path(language_dir).name)
    definitions = {row["word"]: row["definition"] for row in read_jsonl(language_dir / "definitions.jsonl")}
    return [
        Usage(
            word=row["word"],
            sentence_id=row["sentence_id"],
            sentence=row["text"],
            start=int(row["start"]),
            end=int(row["end"]),
            year=str(row.get("year") or row.get("period_label") or "unknown"),
            definition=definitions[row["word"]],
            english_definition=info.get(row["word"], {}).get("english", ""),
            other_meanings=info.get(row["word"], {}).get("meanings", []),
        )
        for row in read_jsonl(language_dir / "usages.jsonl")
    ]


def load_labels(language_dir):
    path = language_dir / "subtask2.jsonl"
    if not path.is_file():
        return None
    return {(row["word"], row["sentence_id"]): row["label"] for row in read_jsonl(path)}
