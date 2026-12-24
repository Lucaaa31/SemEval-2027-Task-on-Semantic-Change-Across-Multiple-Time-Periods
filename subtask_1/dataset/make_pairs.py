"""Turn the source datasets into same-sense / different-sense sentence pairs.

Shared by the notebooks in this folder, which build the fine-tuning dataset, and
used before them to draw the sample for the manual check (`draw`, `sample`).
Sources are read from the T7 disk; see subtask_1/LOGBOOK.md, section 5.
"""

import csv
import gzip
import html
import io
import json
import random
import re
import zipfile
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DATASETS = Path("/Volumes/T7 - Data/datasets")
OUTPUT = Path(__file__).resolve().parents[1] / "data"
DEV_WORDS = {"kvinna", "skär", "fröken", "dumpa", "exportera", "fru", "herre", "förort", "suga", "motiv"}
CONTENT_POS = {"noun", "verb", "adj", "adv"}
MIN_WORDS = 4
MIN_YEAR = 1800  # older quotations are dropped; undated examples are kept
RECENT = 1950  # first year of the recent period
PERIODS = ("old", "cross", "recent", "undated")


def usage(text, start, end, sense, gloss="", year=None):
    return {"text": text, "start": start, "end": end, "sense": sense, "gloss": gloss, "year": year}


def locate(word, example):
    """Character span of the target: the marked form if reliable, else the headword itself."""
    text = example["text"]
    # When several words are marked, try first those that look like the headword
    marks = sorted(example.get("bold_text_offsets") or [], key=lambda m: text[m[0]:m[0] + 3].lower() != word[:3].lower())
    for start, end in marks:
        form = text[start:end]
        if len(form) >= 3 and re.fullmatch(r"[\w'’\u0301-]+", form):
            # The mark must cover a whole word
            if not (start and text[start - 1].isalnum()) and not (end < len(text) and text[end].isalnum()):
                return start, end
    match = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE)
    return match.span() if match else None


def first_year(ref):
    """First date of a citation, which is the original one when a later edition is also cited.

    Decades ("1310s") and opening centuries ("17th century") count as dates too."""
    ref = unicodedata.normalize("NFKC", ref)  # "13ᵗʰ" becomes "13th"
    century = re.match(r"\W*(?:(?:c|ca|a|early|mid|late|to)\b\W*)*(\d{1,2})(?:st|nd|rd|th)[\s-]+(?:century|c\.)", ref, re.IGNORECASE)
    if century:
        # The 20th century spans two periods, so it gives no usable date
        return (int(century[1]) - 1) * 100 if int(century[1]) < 20 else None
    year = re.search(r"\b(1[0-9]\d\d|20[0-2]\d)s?\b", ref)
    return int(year[1]) if year else None


def wiktionary(filename, lang):
    """{(word, pos, etymology): [usages]}; a sense is identified by its path of glosses."""
    words = defaultdict(list)
    with gzip.open(DATASETS / "wiktionary" / filename, "rt", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            word = entry.get("word", "")
            if entry.get("lang_code") != lang or entry.get("pos") not in CONTENT_POS:
                continue
            if len(word) < 3 or not re.fullmatch(r"[\w\u0301-]+", word):
                continue
            key = (word, entry["pos"], entry.get("etymology_number") or entry.get("etymology_index") or 0)
            for sense in entry.get("senses", []):
                glosses = tuple(sense.get("glosses") or [])
                if not glosses or sense.get("form_of") or sense.get("alt_of"):
                    continue
                for example in sense.get("examples") or []:
                    if len((example.get("text") or "").split()) < MIN_WORDS:
                        continue
                    year = first_year(example.get("ref") or "")
                    if year and year < MIN_YEAR:
                        continue
                    span = locate(word, example)
                    if span:
                        words[key].append(usage(example["text"], *span, glosses, " > ".join(glosses), year))
    return words


def senseval3():
    words = defaultdict(list)
    with tarfile.open(DATASETS / "es_senseval3" / "wsd_es_dataset.tar.gz") as tar:
        base = "wsd_es_dataset/Senseval-3-spanish/SpanishLS."
        read = lambda name: tar.extractfile(base + name).read().decode("latin1")
        train, test = read("train/Spanish-samples.train.raw.xml"), read("test/Spanish-samples.test.raw.xml")
        key = {l.split()[1]: l.split()[2] for l in read("test/SpanishLS.test.key").splitlines() if l.strip()}
    for part, xml in (("train", train), ("test", test)):
        for item in re.finditer(r'<instance id="([^"]+)".*?</instance>', xml, re.S):
            sense = re.search(r'senseid="([^"]+)"', item[0]) if part == "train" else None
            sense = sense[1] if sense else key.get(item[1])
            sentence = re.search(r"<target>(.*?)</target>", item[0], re.S)
            if not sense or not sentence:
                continue
            parts = re.split(r"<head>(.*?)</head>", re.sub(r"\s+", " ", sentence[1]).strip())
            if len(parts) < 3:
                continue
            left, head = html.unescape(parts[0]), html.unescape(parts[1])
            text = left + head + html.unescape("".join(parts[2:]))
            # Instance ids look like "arte.n.12": the headword is kept apart from its part of speech
            words[tuple(item[1].split(".")[:2])].append(usage(text, len(left), len(left) + len(head), (sense,), sense, 2000))
    return words


def russe():
    words = defaultdict(list)
    with zipfile.ZipFile(DATASETS / "ru_russe2018" / "russe-wsi-kit.zip") as z:
        for name in z.namelist():
            if not name.endswith("/train.csv"):
                continue
            # Sub-datasets use different sense inventories, so a word is kept separate in each
            source = name.split("/")[-2]
            for row in csv.DictReader(io.TextIOWrapper(z.open(name), "utf-8"), delimiter="\t"):
                if not row["positions"]:
                    continue
                start, end = map(int, row["positions"].split(",")[0].split("-"))
                # Some spans cover only part of the word, or another word
                text = row["context"]
                while start > 0 and text[start - 1].isalnum():
                    start -= 1
                while end < len(text) and text[end].isalnum():
                    end += 1
                if text[start:end].strip()[:2].lower() != row["word"][:2].lower():
                    continue
                words[(row["word"], source)].append(
                    usage(text, start, end, (row["gold_sense_id"],), f"{source} {row['gold_sense_id']}"))
    return words


def pair(word, source, label, a, b):
    return {"source": source, "word": word, "label": label, "a": a, "b": b}


def swewic():
    pairs = []
    with zipfile.ZipFile(DATASETS / "sv_swewic" / "swewic.zip") as z:
        for line in z.open("swewic/swewic_train.jsonl"):
            r = json.loads(line)
            word = r["meta"]["first_sense_id"].split("..")[0]
            if word in DEV_WORDS:
                continue
            a, b = (usage(r[s]["context"], r[s]["word"]["location"]["start"], r[s]["word"]["location"]["stop"],
                          (r["meta"][f"{s}_sense_id"],), r["meta"][f"{s}_sense_id"]) for s in ("first", "second"))
            pairs.append(pair(word, "SV SweWiC", int(r["label"] == "same_sense"), a, b))
    return pairs


def wic_ita():
    pairs = []
    with zipfile.ZipFile(DATASETS / "it_wicita" / "wicita.zip") as z:
        root = z.namelist()[0]
        for name in ("binary/train.jsonl", "binary/dev.jsonl", "gold_truth/binary/test.jsonl"):
            for line in z.open(root + name):
                r = json.loads(line)
                a, b = (usage(r[f"sentence{i}"], r[f"start{i}"], r[f"end{i}"], ()) for i in (1, 2))
                pairs.append(pair(r["lemma"], "IT WiC-ITA", r["label"], a, b))
    return pairs


def nested(a, b):
    """True if one sense contains the other or both are subsenses of the same sense."""
    return a[0] == b[0] if len(a) > 1 or len(b) > 1 else False


def draw(words, source, rng, per_word=1):
    """Up to `per_word` same-sense and as many different-sense pairs for each word."""
    pairs = []
    for key, usages in words.items():
        unique = list({u["text"]: u for u in usages}.values())
        same = [(a, b) for i, a in enumerate(unique) for b in unique[i + 1:] if a["sense"] == b["sense"]]
        diff = [(a, b) for i, a in enumerate(unique) for b in unique[i + 1:]
                if a["sense"] != b["sense"] and not nested(a["sense"], b["sense"])]
        k = min(len(same), len(diff), per_word)
        pairs += [pair(key[0], source, 1, *p) for p in rng.sample(same, k)]
        pairs += [pair(key[0], source, 0, *p) for p in rng.sample(diff, k)]
    return pairs


SOURCES = {
    "SV SweWiC": lambda rng: swewic(),
    "NL Wiktionary": lambda rng: draw(wiktionary("nl-extract.jsonl.gz", "nl"), "NL Wiktionary", rng),
    "ES Senseval-3": lambda rng: draw(senseval3(), "ES Senseval-3", rng),
    "ES Wiktionary": lambda rng: draw(wiktionary("es-extract.jsonl.gz", "es"), "ES Wiktionary", rng),
    "IT WiC-ITA": lambda rng: wic_ita(),
    "IT Wiktionary": lambda rng: draw(wiktionary("it-extract.jsonl.gz", "it"), "IT Wiktionary", rng),
    "RU RUSSE": lambda rng: draw(russe(), "RU RUSSE", rng),
    "RU Wiktionary": lambda rng: draw(wiktionary("ru-extract.jsonl.gz", "ru"), "RU Wiktionary", rng),
    "EN Wiktionary": lambda rng: draw(wiktionary("en-edition-English.jsonl.gz", "en"), "EN Wiktionary", rng),
}


def sample(source, n_each=5, seed=0):
    """n_each same-sense and n_each different-sense pairs from distinct words, shuffled."""
    rng = random.Random(f"{seed}-{source}")
    pairs = SOURCES[source](rng)
    rng.shuffle(pairs)
    chosen, seen = [], set()
    for label in (1, 0):
        n = 0
        for p in pairs:
            if p["label"] == label and p["word"] not in seen and n < n_each:
                chosen.append(p)
                seen.add(p["word"])
                n += 1
    rng.shuffle(chosen)
    return chosen, pairs


# --- Building the dataset -------------------------------------------------


def period(a, b):
    if a["year"] is None or b["year"] is None:
        return "undated"
    return ("recent", "cross", "old")[(a["year"] < RECENT) + (b["year"] < RECENT)]


def record(lang, source, word, label, a, b):
    row = {"lang": lang, "source": source, "word": word, "label": label, "period": period(a, b)}
    for i, u in ((1, a), (2, b)):
        row |= {f"text{i}": u["text"], f"start{i}": u["start"], f"end{i}": u["end"],
                f"year{i}": u["year"], f"sense{i}": u["gloss"] or None}
    return row


def candidates(words, lang, source, rng, max_usages=60):
    """{word: {(source, period): {label: [pairs in random order]}}}, for sources that group usages by sense.

    `max_usages` per entry bounds the number of pairs of very frequent words."""
    pools = {}
    for key, usages in words.items():
        senses = defaultdict(set)
        for u in usages:
            senses[u["text"]].add(u["sense"])
        # A sentence listed under several senses cannot tell them apart
        unique = [u for u in {u["text"]: u for u in usages}.values() if len(senses[u["text"]]) == 1]
        if len(unique) > max_usages:
            unique = rng.sample(unique, max_usages)
        # Senses are comparable only within the same source: RUSSE has one inventory per sub-dataset
        name = f"{source}/{key[1]}" if source == "RUSSE" else source
        prefix = "/".join(map(str, key[1:]))
        unique = [u | {"gloss": f"{prefix}: {u['gloss']}"} for u in unique]
        for i, a in enumerate(unique):
            for b in unique[i + 1:]:
                label = int(a["sense"] == b["sense"])
                if label or not nested(a["sense"], b["sense"]):
                    pools.setdefault(key[0], {}).setdefault((name, period(a, b)), {0: [], 1: []})[label].append((a, b))
    for groups in pools.values():
        for by_label in groups.values():
            for pairs in by_label.values():
                rng.shuffle(pairs)
    return {"lang": lang, "pools": pools}


def select(found, periods, rng, n=None, per_word=None, used=()):
    """Balanced pairs drawn in rounds: each round gives every word one same-sense and one
    different-sense pair, so pairs per word are cut before words. The two come from the same
    source and period, so that neither reveals the label. Stops at `n` pairs or after
    `per_word` rounds. Words not in `used` come first."""
    twos = {}
    for word, groups in found["pools"].items():
        twos[word] = [(name, when, same, diff) for (name, when), by_label in groups.items() if when in periods
                      for same, diff in zip(by_label[1], by_label[0])]
        rng.shuffle(twos[word])
    order = list(twos)
    rng.shuffle(order)
    order.sort(key=lambda w: w in used)
    chosen, seen, k = [], set(), 0
    while order and (per_word is None or k < per_word):
        order = [w for w in order if k < len(twos[w])]
        for word in order:
            if n is not None and len(chosen) + 2 > n:
                return chosen
            name, _, same, diff = twos[word][k]
            texts = [(word, frozenset((a["text"], b["text"]))) for a, b in (same, diff)]
            # The same two sentences can appear in two entries of a word: keep them once
            if any(t in seen for t in texts) or texts[0] == texts[1]:
                continue
            seen.update(texts)
            chosen += [record(found["lang"], name, word, 1, *same), record(found["lang"], name, word, 0, *diff)]
        k += 1
    return chosen


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save(lang, rows):
    """Write one language to by_language/<lang>.jsonl, giving each pair its id."""
    rows = [{"id": f"{lang}-{i:05d}"} | row for i, row in enumerate(rows)]
    write_jsonl(OUTPUT / "by_language" / f"{lang}.jsonl", rows)
    return rows


def summary(rows):
    print(f"{'source':<28}{'period':<9}{'pairs':>7}{'same':>7}{'diff':>7}{'words':>7}")
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"], row["period"]].append(row)
    for (source, name), group in sorted(groups.items(), key=lambda g: (g[0][0], PERIODS.index(g[0][1]))) + [(("total", ""), rows)]:
        labels = Counter(row["label"] for row in group)
        print(f"{source:<28}{name:<9}{len(group):>7}{labels[1]:>7}{labels[0]:>7}{len({row['word'] for row in group}):>7}")


def show(rows, n=6, seed=0):
    """Print random pairs with the target in [[brackets]]."""
    for row in random.Random(seed).sample(rows, n):
        print(f"{row['id']}  {row['word']}  {'SAME' if row['label'] else 'DIFFERENT'} sense  ({row['source']}, {row['period']})")
        for i in "12":
            text, start, end = row["text" + i], row["start" + i], row["end" + i]
            print(f"  {i}. {text[:start]}[[{text[start:end]}]]{text[end:]}")
            print(f"     {row['year' + i] or 'no date'} | {row['sense' + i] or 'sense not given'}")
        print()
