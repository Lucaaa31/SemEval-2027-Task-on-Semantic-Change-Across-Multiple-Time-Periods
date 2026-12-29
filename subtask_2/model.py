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


PROMPTS = {
    "official": official_prompt,
    "marked": marked_prompt,
    "marked_year": marked_year_prompt,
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
