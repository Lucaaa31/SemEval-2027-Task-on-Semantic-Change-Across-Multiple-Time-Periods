import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def official_prompt(usage):
    return (
        f'Does the meaning of "{usage.word}" in the sentence match the definition?\n\n'
        f"Sentence: {usage.sentence}\n"
        f"Definition: {usage.definition}\n\n"
        "Answer YES or NO."
    )


def marked_prompt(usage):
    return (
        f'Does the meaning of "{usage.word}", marked with <target> in the sentence, '
        "match the definition?\n\n"
        f"Sentence: {usage.marked_sentence}\n"
        f"Definition: {usage.definition}\n\n"
        "Answer YES or NO."
    )


def marked_year_prompt(usage):
    return (
        f'Does the meaning of "{usage.word}", marked with <target> in the sentence, '
        "match the definition?\n\n"
        f"Sentence (year {usage.year}): {usage.marked_sentence}\n"
        f"Definition: {usage.definition}\n\n"
        "Answer YES or NO."
    )


def english_prompt(usage):
    return (
        f'Does the meaning of "{usage.word}", marked with <target> in the sentence, '
        "match the definition?\n\n"
        f"Sentence: {usage.marked_sentence}\n"
        f"Definition: {usage.english_definition}\n\n"
        "Answer YES or NO."
    )


def meanings_prompt(usage):
    meanings = "\n".join(f"- {meaning}" for meaning in usage.other_meanings)
    return (
        f'Does the meaning of "{usage.word}", marked with <target> in the sentence, '
        "match the definition?\n\n"
        f"Sentence: {usage.marked_sentence}\n"
        f"Definition: {usage.definition}\n\n"
        f'Other meanings of "{usage.word}":\n{meanings}\n\n'
        "Answer YES if the definition fits the sentence, or NO if another meaning fits better."
    )


def compare_prompt(usage):
    return (
        f"Sentence: {usage.marked_sentence}\n"
        f"Definition: {usage.definition}\n\n"
        f'In one short English sentence, compare what "{usage.word}", marked with <target>, '
        "refers to in this sentence with every condition in the definition. "
        "Do not answer yes or no."
    )

def compare_strict_prompt(usage):
    return (
        f"Sentence: {usage.marked_sentence}\n"
        f"Definition: {usage.definition}\n\n"
        f'In one short English sentence, say what "{usage.word}", marked with <target>, means in this '
        "sentence, and whether that is the sense in the definition or a different sense of the word. "
        "Do not assume anything the sentence does not say. Do not answer yes or no."
    )


def answer_prompt(usage, note):
    return (
        f'Does the meaning of "{usage.word}", marked with <target> in the sentence, '
        "match the definition?\n\n"
        f"Sentence: {usage.marked_sentence}\n"
        f"Definition: {usage.definition}\n\n"
        f"Note: {note}\n\n"
        "Answer YES or NO."
    )


PROMPTS = {
    "official": official_prompt,
    "marked": marked_prompt,
    "marked_year": marked_year_prompt,
    "english": english_prompt,
    "meanings": meanings_prompt,
    "compare": compare_prompt,
    "compare_strict": compare_strict_prompt
}


def load_model(name):
    # left padding, so the last position is always the end of the prompt
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=quantization, device_map={"": 0}
    )
    return tokenizer, model.eval()


def single_token_id(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is {len(ids)} tokens for this tokenizer, expected 1")
    return ids[0]


@torch.inference_mode()
def yes_probabilities(tokenizer, model, questions, batch_size):
    yes_id = single_token_id(tokenizer, "YES")
    no_id = single_token_id(tokenizer, "NO")

    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for question in questions
    ]

    # sort by length to reduce padding
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    probabilities = [0.0] * len(texts)

    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        # the chat template already adds the special tokens
        inputs = tokenizer(
            [texts[i] for i in batch], padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(model.device)

        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()

        yes = torch.sigmoid(logits[:, yes_id] - logits[:, no_id])
        for i, probability in zip(batch, yes.tolist()):
            probabilities[i] = probability

        print(f"\r  {start + len(batch)}/{len(texts)} usages", end="", flush=True)
    print()
    return probabilities


@torch.inference_mode()
def write_notes(tokenizer, model, questions, batch_size, max_new_tokens=80):
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for question in questions
    ]
    notes = []
    token_count = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(
            batch, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
        token_count += (new_tokens != tokenizer.pad_token_id).sum().item()
        notes += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return notes, token_count
