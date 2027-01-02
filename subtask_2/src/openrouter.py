import json
import os
import threading
import time
import urllib.error
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"
SECONDS_BETWEEN_REQUESTS = 3.2
SECONDS_WHEN_BUSY = 10
ATTEMPTS = 20

lock = threading.Lock()
next_request = 0.0


class Stopped(Exception):
    pass


def check_setup(parser, model):
    if not model.endswith(":free"):
        parser.error(f"{model} is not a free model")
    if not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("OPENROUTER_API_KEY is missing: start it with uv run --env-file .env")


def wait_for_turn():
    global next_request
    with lock:
        time.sleep(max(0, next_request - time.time()))
        next_request = time.time() + SECONDS_BETWEEN_REQUESTS


def ask(model, question, effort, read_answer):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,
        "max_tokens": 16000,
        "reasoning": {"effort": effort},
    }
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}
    request = urllib.request.Request(URL, json.dumps(body).encode(), headers)

    for _ in range(ATTEMPTS):
        wait_for_turn()
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                text = json.load(response)["choices"][0]["message"]["content"]
            return read_answer(json.loads(text[text.index("{") : text.rindex("}") + 1]))
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")[:300]
            if "per-day" in message:
                raise Stopped("daily limit reached")
            if error.code != 429 and error.code < 500:
                raise Stopped(f"error {error.code}: {message}")
            time.sleep(SECONDS_WHEN_BUSY)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            print(f"  no valid answer ({error}), trying again")
    raise Stopped(f"no answer after {ATTEMPTS} attempts")
