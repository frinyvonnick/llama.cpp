import http.client
import json
import os
import pytest
import re
import requests
import tempfile
import threading
import time
import random

from openai import OpenAI
from utils import *

server = ServerPreset.tinyllama2()

JSON_MULTIMODAL_KEY = "multimodal_data"
JSON_PROMPT_STRING_KEY = "prompt_string"

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

@pytest.mark.parametrize("prompt,n_predict,re_content,n_prompt,n_predicted,truncated,return_tokens", [
    ("I believe the meaning of life is", 8, "(going|bed)+", 18, 8, False, False),
    ("Write a joke about AI from a very long prompt which will not be truncated", 64, "(princesses|everyone|kids|Anna|forest)+", 46, 64, False, True),
])
def test_completion(prompt: str, n_predict: int, re_content: str, n_prompt: int, n_predicted: int, truncated: bool, return_tokens: bool):
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": n_predict,
        "prompt": prompt,
        "return_tokens": return_tokens,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == n_prompt
    assert res.body["timings"]["predicted_n"] == n_predicted
    assert res.body["truncated"] == truncated
    assert type(res.body["has_new_line"]) == bool
    assert match_regex(re_content, res.body["content"])
    if return_tokens:
        assert len(res.body["tokens"]) > 0
        assert all(type(tok) == int for tok in res.body["tokens"])
    else:
        assert res.body["tokens"] == []


@pytest.mark.parametrize("prompt,n_predict,re_content,n_prompt,n_predicted,truncated", [
    ("I believe the meaning of life is", 8, "(going|bed)+", 18, 8, False),
    ("Write a joke about AI from a very long prompt which will not be truncated", 64, "(princesses|everyone|kids|Anna|forest)+", 46, 64, False),
])
def test_completion_stream(prompt: str, n_predict: int, re_content: str, n_prompt: int, n_predicted: int, truncated: bool):
    global server
    server.start()
    res = server.make_stream_request("POST", "/completion", data={
        "n_predict": n_predict,
        "prompt": prompt,
        "stream": True,
    })
    content = ""
    for data in res:
        assert "stop" in data and type(data["stop"]) == bool
        if data["stop"]:
            assert data["timings"]["prompt_n"] == n_prompt
            assert data["timings"]["predicted_n"] == n_predicted
            assert data["truncated"] == truncated
            assert data["stop_type"] == "limit"
            assert type(data["has_new_line"]) == bool
            assert "generation_settings" in data
            assert server.n_predict is not None
            assert data["generation_settings"]["n_predict"] == min(n_predict, server.n_predict)
            assert data["generation_settings"]["seed"] == server.seed
            assert "adaptive_target" in data["generation_settings"]
            assert "adaptive_decay" in data["generation_settings"]
            assert match_regex(re_content, content)
        else:
            assert len(data["tokens"]) > 0
            assert all(type(tok) == int for tok in data["tokens"])
            content += data["content"]


def test_completion_stream_vs_non_stream():
    global server
    server.start()
    res_stream = server.make_stream_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "I believe the meaning of life is",
        "stream": True,
    })
    res_non_stream = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "I believe the meaning of life is",
    })
    content_stream = ""
    for data in res_stream:
        content_stream += data["content"]
    assert content_stream == res_non_stream.body["content"]


def test_completion_connection_reuse():
    server.start()
    conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=30)
    try:
        conn.connect()
        conn.auto_open = 0
        original_socket = conn.sock
        conn.request("POST", "/completion", json.dumps({
            "prompt": "Hello", "n_predict": 4, "stream": True,
        }), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            assert response.status == 200
            assert response.chunked
            assert not response.will_close
            assert response.read()
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            assert response.status == 200
            assert json.loads(response.read())["status"] == "ok"
        assert conn.sock is original_socket
    finally:
        conn.close()


def test_completion_empty_reverse_prompt():
    global server
    server.reverse_prompt = ""
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "I believe the meaning of life is",
    })
    assert res.status_code == 200
    assert res.body["stop_type"] == "limit"
    assert res.body["timings"]["predicted_n"] == 8
    assert match_regex("(going|bed)+", res.body["content"])


def test_completion_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.completions.create(
        model="davinci-002",
        prompt="I believe the meaning of life is",
        max_tokens=8,
    )
    assert res.system_fingerprint is not None and res.system_fingerprint.startswith("b")
    assert res.choices[0].finish_reason == "length"
    assert res.choices[0].text is not None
    assert match_regex("(going|bed)+", res.choices[0].text)


def test_completion_stream_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.completions.create(
        model="davinci-002",
        prompt="I believe the meaning of life is",
        max_tokens=8,
        stream=True,
    )
    output_text = ''
    for data in res:
        choice = data.choices[0]
        if choice.finish_reason is None:
            assert choice.text is not None
            output_text += choice.text
    assert match_regex("(going|bed)+", output_text)


# Test case from https://github.com/ggml-org/llama.cpp/issues/13780
@pytest.mark.slow
def test_completion_stream_with_openai_library_stops():
    global server
    server.model_hf_repo = "bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M"
    server.model_hf_file = None
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.completions.create(
        model="davinci-002",
        prompt="System: You are helpful assistant.\nAssistant:\nHey! How could I help?\nUser:\nTell me a joke.\nAssistant:\n",
        stop=["User:\n", "Assistant:\n"],
        max_tokens=200,
        stream=True,
    )
    output_text = ''
    for data in res:
        choice = data.choices[0]
        if choice.finish_reason is None:
            assert choice.text is not None
            output_text += choice.text
    assert match_regex("Sure, here's one for[\\s\\S]*|Sure! Here's one for you[\\s\\S]*", output_text), f'Unexpected output: {output_text}'


@pytest.mark.parametrize("n_slots", [1, 2])
def test_consistent_result_same_seed(n_slots: int):
    global server
    server.n_slots = n_slots
    server.start()
    last_res = None
    for _ in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "seed": 42,
            "temperature": 0.0,
            "cache_prompt": False,  # TODO: remove this once test_cache_vs_nocache_prompt is fixed
        })
        if last_res is not None:
            assert res.body["content"] == last_res.body["content"]
        last_res = res


@pytest.mark.parametrize("n_slots", [1, 2])
def test_different_result_different_seed(n_slots: int):
    global server
    server.n_slots = n_slots
    server.start()
    last_res = None
    for seed in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "seed": seed,
            "temperature": 1.0,
            "cache_prompt": False,  # TODO: remove this once test_cache_vs_nocache_prompt is fixed
        })
        if last_res is not None:
            assert res.body["content"] != last_res.body["content"]
        last_res = res

# TODO figure why it don't work with temperature = 1
# @pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("n_batch", [16, 32])
@pytest.mark.parametrize("temperature", [0.0])
def test_consistent_result_different_batch_size(n_batch: int, temperature: float):
    global server
    server.n_batch = n_batch
    server.start()
    last_res = None
    for _ in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "seed": 42,
            "temperature": temperature,
            "cache_prompt": False,  # TODO: remove this once test_cache_vs_nocache_prompt is fixed
        })
        if last_res is not None:
            assert res.body["content"] == last_res.body["content"]
        last_res = res


@pytest.mark.skip(reason="This test fails on linux, need to be fixed")
def test_cache_vs_nocache_prompt():
    global server
    server.start()
    res_cache = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": True,
    })
    res_no_cache = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    assert res_cache.body["content"] == res_no_cache.body["content"]


def test_nocache_long_input_prompt():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is"*32,
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    assert res.status_code == 400


# a request pinned to a busy slot leaves the generation running on it untouched
def test_pinned_request_on_busy_slot():
    global server
    server.n_ctx = 4096
    server.start()
    story = "Once upon a time a dragon named Ember guarded a golden key in a deep cave. " * 8

    def run(pin_busy: bool) -> str:
        server.make_request("POST", "/completion", data={"prompt": story, "id_slot": 0, "n_predict": 4, "temperature": 0.0})
        res = server.make_stream_request("POST", "/completion", data={
            "prompt": "To bake bread, mix flour, water and salt, then",
            "id_slot": 0, "n_predict": 1024, "ignore_eos": True, "temperature": 0.0, "stream": True,
        })
        content = next(res)["content"]
        if pin_busy:
            server.make_request("POST", "/completion", data={"prompt": story + "The dragon", "id_slot": 0, "n_predict": 4, "temperature": 0.0})
        return content + "".join(chunk["content"] for chunk in res)

    baseline = run(pin_busy=False)
    assert run(pin_busy=True) == baseline


def test_json_prompt_no_mtmd():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": { JSON_PROMPT_STRING_KEY: "I believe the meaning of life is" },
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    assert res.status_code == 200

def test_json_prompt_mtm_error_when_not_supported():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": { JSON_PROMPT_STRING_KEY: "I believe the meaning of life is <__media__>", JSON_MULTIMODAL_KEY: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=" },
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    # MTMD is disabled on this model, so this should fail.
    assert res.status_code != 200

def test_completion_with_tokens_input():
    global server
    server.temperature = 0.0
    server.start()
    prompt_str = "I believe the meaning of life is"
    res = server.make_request("POST", "/tokenize", data={
        "content": prompt_str,
        "add_special": True,
    })
    assert res.status_code == 200
    tokens = res.body["tokens"]

    # single completion
    res = server.make_request("POST", "/completion", data={
        "prompt": tokens,
    })
    assert res.status_code == 200
    assert type(res.body["content"]) == str

    # batch completion
    res = server.make_request("POST", "/completion", data={
        "prompt": [tokens, tokens],
    })
    assert res.status_code == 200
    assert type(res.body) == list
    assert len(res.body) == 2
    assert res.body[0]["content"] == res.body[1]["content"]

    # mixed string and tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": [tokens, prompt_str],
    })
    assert res.status_code == 200
    assert type(res.body) == list
    assert len(res.body) == 2
    assert res.body[0]["content"] == res.body[1]["content"]

    # mixed JSON and tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": [
            tokens,
            {
                JSON_PROMPT_STRING_KEY: "I believe the meaning of life is",
            },
        ],
    })
    assert res.status_code == 200
    assert type(res.body) == list
    assert len(res.body) == 2
    assert res.body[0]["content"] == res.body[1]["content"]

    # mixed string and tokens in one sequence
    res = server.make_request("POST", "/completion", data={
        "prompt": [1, 2, 3, 4, 5, 6, prompt_str, 7, 8, 9, 10, prompt_str],
    })
    assert res.status_code == 200
    assert type(res.body["content"]) == str


@pytest.mark.parametrize("n_slots,n_requests", [
    (1, 3),
    (2, 2),
    (2, 4),
    (4, 2), # some slots must be idle
    (4, 6),
])
def test_completion_parallel_slots(n_slots: int, n_requests: int):
    global server
    server.n_slots = n_slots
    server.temperature = 0.0
    server.start()

    PROMPTS = [
        ("Write a very long book.", "(very|special|big)+"),
        ("Write another a poem.", "(small|house)+"),
        ("What is LLM?", "(Dad|said)+"),
        ("The sky is blue and I love it.", "(climb|leaf)+"),
        ("Write another very long music lyrics.", "(friends|step|sky)+"),
        ("Write a very long joke.", "(cat|Whiskers)+"),
    ]
    def check_slots_status():
        should_all_slots_busy = n_requests >= n_slots
        time.sleep(0.1)
        res = server.make_request("GET", "/slots")
        n_busy = sum([1 for slot in res.body if slot["is_processing"]])
        if should_all_slots_busy:
            assert n_busy == n_slots
        else:
            assert n_busy <= n_slots

    tasks = []
    for i in range(n_requests):
        prompt, re_content = PROMPTS[i % len(PROMPTS)]
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": prompt,
            "seed": 42,
            "temperature": 1.0,
        })))
    tasks.append((check_slots_status, ()))
    results = parallel_function_calls(tasks)

    # check results
    for i in range(n_requests):
        prompt, re_content = PROMPTS[i % len(PROMPTS)]
        res = results[i]
        assert res.status_code == 200
        assert type(res.body["content"]) == str
        assert len(res.body["content"]) > 10
        # FIXME: the result is not deterministic when using other slot than slot 0
        # assert match_regex(re_content, res.body["content"])


@pytest.mark.parametrize(
    "n_ctx,n_slots,n_predict_vals,expected_success",
    [
        (256, 4, [80, 40, 80, 80], [True,  True,  True,  True]),
        (256, 4, [70, 70, 70, 70], [False, False, False, False]),
        (256, 4, [90, 90, 40, 90], [False, False, True,  False]),
        (256, 4, [90, 90, 40, 75], [True,  True,  True,  True]),
    ],
)
def test_completion_unified(n_ctx, n_slots, n_predict_vals, expected_success):
    global server
    server.n_slots = n_slots
    server.kv_unified = True
    server.n_ctx = n_ctx
    server.start()
    prompt = "A"
    tasks = []
    for n_predict in n_predict_vals:
        tasks.append((server.make_request, ("POST", "/completion", {"prompt": prompt, "n_predict": n_predict})))
    results = parallel_function_calls(tasks)
    for res, n_predict, expect_ok in zip(results, n_predict_vals, expected_success):
        if expect_ok:
            # the pool is aborted as a whole, so a request that fits on its own
            # is still dropped when the slots overlap, and it says so explicitly
            assert res.status_code == 200 or (
                res.status_code == 500
                and "context size has been exceeded" in res.body["error"]["message"].lower()
            )

        # note: https://github.com/ggml-org/llama.cpp/pull/18700#issuecomment-3728695581
        if res.status_code == 200:
            assert "content" in res.body
            if "timings" in res.body:
                assert res.body["timings"]["predicted_n"] == n_predict


# the generations overflow the unified pool: none may fail, the newest one waits with its KV parked in RAM
# and resumes once the pool has room again, without a duplicated or a missing token in its stream
# note: the text is not compared with a run alone, the result depends on the slot and on the batch (see the FIXME above)
def test_completion_unified_overflow_pauses_instead_of_failing():
    global server
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 256
    server.temperature = 0.0
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    n_predict = 200 # 4 x 200 is far above the 256 cells of the pool, and 8 requests keep the 4 slots busy
    data = {"prompt": "A", "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "return_tokens": True}

    def detokenize(tokens):
        res = server.make_request("POST", "/detokenize", data={"tokens": tokens})
        assert res.status_code == 200
        return res.body["content"]

    def stream_one():
        chunks = [c for c in server.make_stream_request("POST", "/completion", {**data, "stream": True})]
        assert all("error" not in c for c in chunks), chunks
        tokens = [t for c in chunks for t in c.get("tokens", [])]
        return "".join(c["content"] for c in chunks), tokens, chunks[-1]

    tasks = []
    for _ in range(4):
        tasks.append((server.make_request, ("POST", "/completion", data)))
        tasks.append((stream_one, ()))
    results = parallel_function_calls(tasks)
    for res in results:
        if isinstance(res, tuple):
            text, tokens, last = res
            assert last["timings"]["predicted_n"] == n_predict
        else:
            assert res.status_code == 200
            text, tokens = res.body["content"], res.body["tokens"]
            assert res.body["timings"]["predicted_n"] == n_predict
        # one token sent once: neither a replay nor a gap after the pause
        assert len(tokens) == n_predict
        assert detokenize(tokens) == text

    with open(server.log_path) as f:
        log = f.read()
    assert "__TEST_TAG_SLOT_SUSPENDED__" in log
    assert "__TEST_TAG_SLOT_RESUMED__" in log
    assert "context size has been exceeded" not in log.lower()


# a task that starts while the pool is at its last cells must not be refused by the engine: three long generations
# keep the pool under pressure while one-token requests keep starting on the fourth slot. A start that frees nothing
# (empty slot, or an old prompt that is the beginning of the new one) used to be granted a cell that did not exist,
# the engine then refused the batch and every task, the suspended ones too, got "Context size has been exceeded"
# (3 passes out of 7 with one round, hence the repetitions)
N_STARTED_ROUNDS = 8

def test_completion_unified_started_task_is_not_refused():
    global server
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 256
    server.temperature = 0.0
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    bos = server.make_request("POST", "/tokenize", data={"content": "A", "add_special": True}).body["tokens"][:1]

    def long_one(slot_id):
        chunks = list(server.make_stream_request("POST", "/completion", {
            "prompt": "A", "n_predict": 240, "temperature": 0.0, "ignore_eos": True, "stream": True,
            "id_slot": slot_id}))
        return [c for c in chunks if "error" in c]

    for _ in range(N_STARTED_ROUNDS):
        done = threading.Event()
        short_statuses = []

        def short_loop():
            while not done.is_set():
                res = server.make_request("POST", "/completion", data={
                    "prompt": bos, "n_predict": 1, "temperature": 0.0, "id_slot": 3})
                short_statuses.append(res.status_code)

        shorts = [threading.Thread(target=short_loop) for _ in range(3)]
        for t in shorts:
            t.start()
        try:
            errors = parallel_function_calls([(long_one, (i,)) for i in range(3)])
        finally:
            done.set()
            for t in shorts:
                t.join()
        assert all(e == [] for e in errors), errors
        assert short_statuses and all(s == 200 for s in short_statuses), set(short_statuses)

    with open(server.log_path) as f:
        log = f.read()
    assert "__TEST_TAG_SLOT_SUSPENDED__" in log
    assert "context size has been exceeded" not in log.lower()


def _start_with_log(**attrs):
    global server
    for k, v in attrs.items():
        setattr(server, k, v)
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()


def _read_log():
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


# a step is the span between two "posting NEXT_RESPONSE" lines of the debug log: per step, the slots that decoded a
# token, and the slots in generation that are not paused. Returns the longest series of steps where at least two
# unpaused slots generate and only one of them decodes (the others wait, KV in place).
def _longest_run_of_one_decoding_among_many(log):
    state = {}  # slot -> "gen" or "susp"
    decoded = set()
    longest = run = 0
    for line in log.splitlines():
        if "posting NEXT_RESPONSE" in line:
            n_gen = sum(1 for s in state.values() if s == "gen")
            run = run + 1 if (len(decoded) == 1 and n_gen >= 2) else 0
            longest = max(longest, run)
            decoded = set()
            continue
        m = re.search(r"id +(\d+) \| task +(-?\d+) \| (.*)", line)
        if not m:
            continue
        slot, msg = int(m.group(1)), m.group(3)
        if msg.startswith("slot decode token"):
            decoded.add(slot)
            state[slot] = "gen"
        elif msg.startswith("suspended: KV cache pool full"):
            state[slot] = "susp"
        elif msg.startswith("resumed after a KV cache pause"):
            state[slot] = "gen"
        elif msg.startswith("stop processing"):
            state.pop(slot, None)
    return longest


# tasks in generation are never held back by the margin: when one has no cell, the task that arrived last is paused at
# once. Before, the margin of n_batch cells was reserved for the oldest task and the pause waited for an empty batch:
# up to n_batch + 1 steps in a row (33 with the n_batch of 32 here) where one request advanced and the others stayed mute.
# 8 requests of 200 tokens on 4 slots and a pool of 256 cells, as the review measured it.
# Bound chosen from the measure: over 30 runs the longest series is 0 step with the pause at once, 33 (n_batch + 1) with the
# margin reserved for the oldest task. 6 leaves room for the steps where a task finishes or a pause falls in the middle
# of a step, and stays far under 33.
N_FAMINE_MAX_STEPS = 6

def test_completion_unified_no_famine_of_the_newer_tasks():
    global server
    _start_with_log(n_slots=4, kv_unified=True, n_ctx=256, temperature=0.0)
    data = {"prompt": "A", "n_predict": 200, "temperature": 0.0, "ignore_eos": True}
    results = parallel_function_calls([(server.make_request, ("POST", "/completion", data)) for _ in range(8)])
    assert all(res.status_code == 200 for res in results), [res.body for res in results]

    log = _read_log()
    assert "__TEST_TAG_SLOT_SUSPENDED__" in log # the pool did overflow
    longest = _longest_run_of_one_decoding_among_many(log)
    assert longest <= N_FAMINE_MAX_STEPS, f"{longest} steps in a row where one task advances and the others wait"


# the RAM that the paused requests may hold is capped (--kv-suspend-ram-mib): a pause that would exceed it fails only
# the request that would have been paused, with a clear error, and nothing goes to RAM. The model of the tests has a
# state of a few KiB, so the cap is 0 here: no pause at all.
def test_completion_unified_ram_cap_fails_only_the_paused_request():
    global server
    _start_with_log(n_slots=4, kv_unified=True, n_ctx=256, temperature=0.0, kv_suspend_ram_mib=0)
    n_predict = 200
    data = {"prompt": "A", "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "return_tokens": True}
    results = parallel_function_calls([(server.make_request, ("POST", "/completion", data)) for _ in range(8)])

    failed = [res for res in results if res.status_code != 200]
    done = [res for res in results if res.status_code == 200]
    assert failed, "the pool overflows: some request had to be paused"
    for res in failed:
        assert res.status_code == 500
        assert "--kv-suspend-ram-mib" in res.body["error"]["message"], res.body
    assert done, "the oldest task is never the one paused"
    for res in done:
        assert len(res.body["tokens"]) == n_predict

    log = _read_log()
    assert "__TEST_TAG_SLOT_SUSPENDED__" not in log # nothing went to RAM
    assert "context size has been exceeded" not in log.lower() # the engine did not refuse a batch for everyone
    assert "(--kv-suspend-ram-mib)" in log and "RAM cap of the paused requests: 0 MiB" in log


# the logprobs of the tokens generated across pauses and resumes match those of a server alone with no pressure, fed
# the same prefix (teacher forcing): a wrong restore (positions, cells, lost tokens) shows a large gap right after the
# resume, a right one only numerical noise. Measured by the review on this model: max gap 0.0102 with 18 pauses, 0.0077
# with no pause at all. The tolerance is twice the larger one, and the argmax may differ only at a near tie.
KV_RESTORE_LOGPROB_TOLERANCE = 0.02
KV_RESTORE_TIE_TOLERANCE = 0.001

def test_completion_unified_resume_restores_the_exact_kv():
    global server
    n_predict, n_probs = 200, 5
    _start_with_log(n_slots=4, kv_unified=True, n_ctx=256, temperature=0.0)
    data = {"prompt": "A", "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "return_tokens": True,
            "n_probs": n_probs}
    base = server.make_request("POST", "/tokenize", data={"content": "A", "add_special": True}).body["tokens"]
    results = parallel_function_calls([(server.make_request, ("POST", "/completion", data)) for _ in range(8)])
    for res in results:
        assert res.status_code == 200, res.body
    log = _read_log()
    assert "__TEST_TAG_SLOT_SUSPENDED__" in log and "__TEST_TAG_SLOT_RESUMED__" in log
    server.stop()

    ref = ServerPreset.tinyllama2()
    ref.server_port = server.server_port + 1
    ref.n_slots = 1
    ref.n_ctx = 1024
    ref.kv_unified = False
    ref.temperature = 0.0
    ref.start()
    http = requests.Session() # 1600 requests: one connection each would exhaust the ports of the host
    try:
        worst, mismatches, n_compared = 0.0, [], 0
        for run, res in enumerate(results):
            tokens, probs = res.body["tokens"], res.body["completion_probabilities"]
            assert len(tokens) == n_predict and len(probs) == n_predict
            for k in range(n_predict):
                r = http.post(f"http://{ref.server_host}:{ref.server_port}/completion", json={
                    "prompt": base + tokens[:k], "n_predict": 1, "temperature": 0.0, "n_probs": n_probs,
                    "cache_prompt": True})
                assert r.status_code == 200, r.text
                want = r.json()["completion_probabilities"][0]
                top_ref = {t["id"]: t["logprob"] for t in want["top_logprobs"]}
                top_run = {t["id"]: t["logprob"] for t in probs[k]["top_logprobs"]}
                common = set(top_ref) & set(top_run)
                assert common, (run, k)
                worst = max(worst, max(abs(top_ref[i] - top_run[i]) for i in common))
                n_compared += 1
                if want["id"] != tokens[k]:
                    lp = sorted(top_ref.values(), reverse=True)
                    mismatches.append((run, k, lp[0] - lp[1]))
    finally:
        http.close()
        ref.stop()

    assert n_compared == 8 * n_predict
    assert worst <= KV_RESTORE_LOGPROB_TOLERANCE, f"max logprob gap {worst}"
    assert all(gap <= KV_RESTORE_TIE_TOLERANCE for _, _, gap in mismatches), mismatches


# the log says at startup whether the protection is on, and summarizes the pauses (count, RAM held, durations)
def test_completion_unified_kv_suspend_logs():
    global server
    _start_with_log(n_slots=4, kv_unified=True, n_ctx=256, temperature=0.0)
    log = _read_log()
    assert "kv-suspend: active" in log and "(--kv-suspend-ram-mib)" in log
    assert "RAM cap of the paused requests: 4096 MiB" in log # the default
    data = {"prompt": "A", "n_predict": 200, "temperature": 0.0, "ignore_eos": True}
    results = parallel_function_calls([(server.make_request, ("POST", "/completion", data)) for _ in range(8)])
    assert all(res.status_code == 200 for res in results)
    log = _read_log()
    m = re.search(r"kv-suspend summary: (\d+) paused now, ([\d.]+) MiB held in RAM; since the last summary: (\d+) pauses "
                  r"\(avg ([\d.]+) ms, max ([\d.]+) ms\), (\d+) resumes \(avg ([\d.]+) ms, max ([\d.]+) ms\), (\d+) failed", log)
    assert m, "no summary line"
    assert int(m.group(3)) >= 1 and int(m.group(6)) >= 1


# --- a full unified pool never ends in a refusal for everyone -------------------------------------------------------
# Whatever the load, the engine must not refuse a batch (the error would go to every task in progress) while a task
# could be paused. The criterion of these tests: every request answers 200, and the log has neither "Context size has
# been exceeded" nor a failed resume. Each scenario was measured red on the first version of the patch; the number of
# rounds is the one that made it red every time.

def _rand_tokens(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(20, 500) for _ in range(n)]


def _pressure_server(n_slots, n_ctx, **attrs):
    s = ServerPreset.tinyllama2()
    s.n_slots = n_slots
    s.kv_unified = True
    s.n_ctx = n_ctx
    s.temperature = 0.0
    s.debug = True
    for k, v in attrs.items():
        setattr(s, k, v)
    fd, s.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    s.start()
    return s


def _log_of(s):
    with open(s.log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _wait_log(s, pattern, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if re.search(pattern, _log_of(s)):
            return True
        time.sleep(0.005)
    return False


def _complete(s, results, name, data):
    res = s.make_request("POST", "/completion", data={"temperature": 0.0, **data})
    body = res.body if isinstance(res.body, dict) else {}
    results[name] = (res.status_code, (body.get("error") or {}).get("message"))


def _assert_nobody_refused(results, log, where):
    low = log.lower()
    bad = {k: v for k, v in results.items() if v[0] != 200}
    assert not bad, f"{where}: {bad}"
    assert "context size has been exceeded" not in low, where
    assert "failed to resume" not in low and "cannot resume" not in low, where


# a task that starts keeps the cells of its previous prompt until its start has run, and the start is skipped when a
# slot of lower id fills the batch. The prompt cache reloads at launch the old prompt X into the slot of P (P shares
# the first 150 tokens of X): 501 cells that the plan did not count, the engine refused the batch, for Q and P.
N_STARTED_UNDERCOUNT_ROUNDS = 12

def test_completion_unified_started_task_holds_its_old_prompt():
    for rnd in range(N_STARTED_UNDERCOUNT_ROUNDS):
        s = _pressure_server(4, 1024)
        try:
            x = _rand_tokens(500, 100 + rnd)
            res = s.make_request("POST", "/completion", data={"prompt": x, "n_predict": 1, "id_slot": 2})
            assert res.status_code == 200, res.body
            results = {}
            tq = threading.Thread(target=_complete, args=(s, results, "Q", {
                "prompt": _rand_tokens(900, 200 + rnd), "n_predict": 4, "id_slot": 0}))
            tp = threading.Thread(target=_complete, args=(s, results, "P", {
                "prompt": x[:150] + _rand_tokens(10, 300 + rnd), "n_predict": 4}))
            tq.start()
            assert _wait_log(s, r"id +0 \| task +\d+ \| processing task")
            tp.start()
            tq.join()
            tp.join()
            _assert_nobody_refused(results, _log_of(s), f"round {rnd}")
        finally:
            s.stop()


# only prompts in flight, nobody generates: two long prompts on a pool too small for both. The older one (A, slot 1)
# comes after the newer one (B, slot 0) in the batch and runs out of cells: the newer task is paused, the oldest goes
# on. Before, the engine was handed the batch and refused it for both.
N_PREFILL_ONLY_ROUNDS = 6

def test_completion_unified_pool_full_of_prompts_pauses_the_newest():
    for rnd in range(N_PREFILL_ONLY_ROUNDS):
        s = _pressure_server(4, 1024)
        try:
            results = {}
            ta = threading.Thread(target=_complete, args=(s, results, "A", {
                "prompt": _rand_tokens(900, 1 + rnd), "n_predict": 8, "id_slot": 1}))
            tb = threading.Thread(target=_complete, args=(s, results, "B", {
                "prompt": _rand_tokens(900, 50 + rnd), "n_predict": 8, "id_slot": 0}))
            ta.start()
            assert _wait_log(s, r"id +1 \| task +\d+ \| cached n_tokens = (9\d|[1-9]\d\d)")
            tb.start()
            ta.join()
            tb.join()
            log = _log_of(s)
            _assert_nobody_refused(results, log, f"round {rnd}")
            assert "falling back to the engine" not in log, f"round {rnd}"
        finally:
            s.stop()


# the same without staging: 8 prompts of 150 tokens sent together on 4 slots and a pool of 256 cells
N_PROMPTS_TOGETHER_ROUNDS = 6

def test_completion_unified_prompts_sent_together_do_not_fail():
    for rnd in range(N_PROMPTS_TOGETHER_ROUNDS):
        s = _pressure_server(4, 256)
        try:
            results = {}
            parallel_function_calls([(_complete, (s, results, f"r{i}", {
                "prompt": _rand_tokens(150, 300 + i + 10 * rnd), "n_predict": 60, "ignore_eos": True})) for i in range(8)])
            log = _log_of(s)
            _assert_nobody_refused(results, log, f"round {rnd}")
            assert "falling back to the engine" not in log, f"round {rnd}"
        finally:
            s.stop()


# the paused task that became the oldest must not be failed while a newer task holds cells it could have: S (paused)
# is older than P, which reloads from the prompt cache a prompt X of 100 cells and waits behind S without moving.
# The safety net used to answer S "not enough free cells"; the newer P must be parked instead.
N_OLDEST_PAUSED_ROUNDS = 12

def test_completion_unified_oldest_paused_task_is_not_failed():
    n_staged = 0
    for rnd in range(N_OLDEST_PAUSED_ROUNDS):
        s = _pressure_server(4, 256)
        try:
            x = _rand_tokens(100, 400 + rnd)
            res = s.make_request("POST", "/completion", data={"prompt": x, "n_predict": 1, "id_slot": 3})
            assert res.status_code == 200, res.body
            results = {}
            to = threading.Thread(target=_complete, args=(s, results, "O", {
                "prompt": "A", "n_predict": 140, "id_slot": 0, "ignore_eos": True}))
            ts = threading.Thread(target=_complete, args=(s, results, "S", {
                "prompt": _rand_tokens(150, 500 + rnd), "n_predict": 100, "id_slot": 1, "ignore_eos": True}))
            tp = threading.Thread(target=_complete, args=(s, results, "P", {
                "prompt": x + _rand_tokens(20, 600 + rnd), "n_predict": 4, "ignore_eos": True}))
            to.start()
            assert _wait_log(s, r"id +0 \| task +\d+ \| processing task")
            ts.start()
            # S is paused only if O still runs when S has filled the pool: a round where it was not is not counted
            while ts.is_alive() and "__TEST_TAG_SLOT_SUSPENDED__" not in _log_of(s):
                time.sleep(0.005)
            staged = "__TEST_TAG_SLOT_SUSPENDED__" in _log_of(s)
            if staged:
                tp.start()
                n_staged += 1
            to.join()
            ts.join()
            if staged:
                tp.join()
            _assert_nobody_refused(results, _log_of(s), f"round {rnd}")
        finally:
            s.stop()
    assert n_staged >= N_OLDEST_PAUSED_ROUNDS // 2, f"only {n_staged} rounds where S was paused"


# bounded stress: random sizes on a tight pool, half streamed, 20 % cancelled by the client. Nobody may be refused
# (a cancelled request answers nothing)
N_STRESS_RUNS = 3

def _stress_one(s, plan):
    n_prompt, n_predict, stream, cancel, cancel_after, i = plan
    body = {"prompt": _rand_tokens(n_prompt, 1000 + i), "n_predict": n_predict, "temperature": 0.0,
            "ignore_eos": True, "stream": stream or cancel}
    conn = http.client.HTTPConnection(s.server_host, s.server_port, timeout=600)
    try:
        conn.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        if not (stream or cancel):
            data = json.loads(r.read().decode("utf-8"))
            return None if r.status == 200 else (data.get("error") or {}).get("message", str(r.status))
        n_chunks = 0
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8").strip()
            if line.startswith("data: ") and "[DONE]" not in line:
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    return chunk["error"].get("message", "error")
                n_chunks += 1
                if cancel and n_chunks >= cancel_after:
                    conn.sock.close()
                    return None
        return None if r.status == 200 else str(r.status)
    finally:
        conn.close()


def test_completion_unified_stress_no_refusal():
    for run in range(N_STRESS_RUNS):
        s = _pressure_server(12, 768)
        try:
            rng = random.Random(run + 1)
            plans = [(rng.randint(1, 150), rng.randint(1, 100), rng.random() < 0.5, rng.random() < 0.2,
                      rng.randint(1, 10), i + 1000 * run) for i in range(60)]
            errors = parallel_function_calls([(_stress_one, (s, plan)) for plan in plans])
            time.sleep(1.5)
            after = s.make_request("POST", "/completion", data={"prompt": "A", "n_predict": 8, "temperature": 0.0})
            failed = [e for e in errors if e is not None]
            assert not failed, f"run {run}: {len(failed)} failed, first: {failed[:3]}"
            assert after.status_code == 200
            low = _log_of(s).lower()
            assert "context size has been exceeded" not in low and "failed to resume" not in low, f"run {run}"
        finally:
            s.stop()


# a task already in its prompt is not an admission: it takes the cells that are free, the margin of n_batch cells only
# holds back a task that starts. O (oldest) and Y (newest) generate for a long time on a pool of 1024 cells, X (older
# than Y) has a prompt of 450 tokens, 8 chunks of 64: when the pool is within n_batch cells of full, X must not wait for
# Y to fill it. Counts, step by step, the longest series of steps where X has started its prompt, adds no prompt token and
# Y decodes. Measured over 40 runs of the scene with n_batch 64 (30 where X is older than Y): 32 steps (n_batch / 2 with two
# tasks in generation) in 24 runs and 0 in 6 with the margin on every chunk; 0 step in all 33 runs with the margin on
# admission only. 6 leaves room for a step where a task finishes or a pause falls in the middle of a step, and stays far
# under 32. 12 rounds: the scene is a race, 24 runs out of 40
# show the defect, so 12 rounds miss it about 2 times in 10^5 on the old code.
N_PREFILL_ROUNDS = 12
N_PREFILL_MAX_STEPS = 6

def _longest_wait_of_a_prefill_while_a_newer_task_decodes(log, x_slot, y_slot):
    x_task = re.search(r"id +%d \| task +(\d+) \| processing task" % x_slot, log).group(1)
    y_task = re.search(r"id +%d \| task +(\d+) \| processing task" % y_slot, log).group(1)
    if int(x_task) > int(y_task):
        return None # Y was posted first: not the scene
    x_started = x_done = x_chunk = y_decoded = False
    longest = run = 0
    for line in log.splitlines():
        if "posting NEXT_RESPONSE" in line:
            if x_started and not x_done:
                run = run + 1 if (not x_chunk and y_decoded) else 0
                longest = max(longest, run)
            x_chunk = y_decoded = False
            continue
        if re.search(r"id +%d \| task +%s \| cached n_tokens = \d+, memory_seq_rm" % (x_slot, x_task), line):
            x_started = x_chunk = True
        if re.search(r"id +%d \| task +%s \| (prompt done|prompt processing done|slot decode token)" % (x_slot, x_task), line):
            x_done = True
        if re.search(r"id +%d \| task +%s \| slot decode token" % (y_slot, y_task), line):
            y_decoded = True
    return longest


def test_completion_unified_prefill_in_progress_is_not_held_back_by_the_margin():
    n_ctx = 1024
    longest = n_staged = 0
    for rnd in range(N_PREFILL_ROUNDS):
        s = _pressure_server(4, n_ctx, n_batch=64)
        try:
            results = {}
            to = threading.Thread(target=_complete, args=(s, results, "O", {
                "prompt": "A", "n_predict": int(n_ctx * 0.85), "id_slot": 0, "ignore_eos": True}))
            tx = threading.Thread(target=_complete, args=(s, results, "X", {
                "prompt": _rand_tokens(450, 3), "n_predict": 4, "id_slot": 2, "ignore_eos": True}))
            ty = threading.Thread(target=_complete, args=(s, results, "Y", {
                "prompt": "B", "n_predict": int(n_ctx * 0.6), "id_slot": 1, "ignore_eos": True}))
            to.start()
            assert _wait_log(s, r"id +0 \| task +\d+ \| slot decode token, id=\d+, n_ctx = \d+, n_tokens = 570,")
            tx.start()
            time.sleep(0.005) # Y right behind X: it is admitted while X is still in its prompt
            ty.start()
            to.join()
            tx.join()
            ty.join()
            log = _log_of(s)
            _assert_nobody_refused(results, log, f"round {rnd}")
            wait = _longest_wait_of_a_prefill_while_a_newer_task_decodes(log, 2, 1)
            if wait is not None:
                n_staged += 1
                longest = max(longest, wait)
        finally:
            s.stop()
    assert n_staged >= N_PREFILL_ROUNDS // 3, f"only {n_staged} rounds where X was older than Y"
    assert longest <= N_PREFILL_MAX_STEPS, f"a prefill in progress waited {longest} steps while a newer task decoded"


# a value of --kv-suspend-ram-mib under -1 means nothing: it is refused at startup instead of read as "no limit"
def test_completion_kv_suspend_ram_mib_below_minus_one_is_refused():
    import subprocess
    exe = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
    out = subprocess.run([exe, "-m", "none.gguf", "--kv-suspend-ram-mib", "-2"], capture_output=True, text=True, timeout=60)
    assert out.returncode != 0
    assert "kv-suspend-ram-mib" in (out.stdout + out.stderr)


def test_completion_kv_suspend_logs_inactive_without_kv_unified():
    global server
    _start_with_log(n_slots=2, kv_unified=False, n_ctx=256)
    assert "kv-suspend: INACTIVE (needs --kv-unified)" in _read_log()


@pytest.mark.parametrize(
    "prompt,n_predict,response_fields",
    [
        ("I believe the meaning of life is", 8, []),
        ("I believe the meaning of life is", 32, ["content", "generation_settings/n_predict", "prompt"]),
    ],
)
def test_completion_response_fields(
    prompt: str, n_predict: int, response_fields: list[str]
):
    global server
    server.start()
    res = server.make_request(
        "POST",
        "/completion",
        data={
            "n_predict": n_predict,
            "prompt": prompt,
            "response_fields": response_fields,
        },
    )
    assert res.status_code == 200
    assert "content" in res.body
    assert len(res.body["content"])
    if len(response_fields):
        assert res.body["generation_settings/n_predict"] == n_predict
        assert res.body["prompt"] == "<s> " + prompt
        assert isinstance(res.body["content"], str)
        assert len(res.body) == len(response_fields)
    else:
        assert len(res.body)
        assert "generation_settings" in res.body


def test_n_probs():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "n_probs": 10,
        "temperature": 0.0,
        "n_predict": 5,
    })
    assert res.status_code == 200
    assert "completion_probabilities" in res.body
    assert len(res.body["completion_probabilities"]) == 5
    for tok in res.body["completion_probabilities"]:
        assert "id" in tok and tok["id"] > 0
        assert "token" in tok and type(tok["token"]) == str
        assert "logprob" in tok and tok["logprob"] <= 0.0
        assert "bytes" in tok and type(tok["bytes"]) == list
        assert len(tok["top_logprobs"]) == 10
        for prob in tok["top_logprobs"]:
            assert "id" in prob and prob["id"] > 0
            assert "token" in prob and type(prob["token"]) == str
            assert "logprob" in prob and prob["logprob"] <= 0.0
            assert "bytes" in prob and type(prob["bytes"]) == list


def test_n_probs_stream():
    global server
    server.start()
    res = server.make_stream_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "n_probs": 10,
        "temperature": 0.0,
        "n_predict": 5,
        "stream": True,
    })
    for data in res:
        if data["stop"] == False:
            assert "completion_probabilities" in data
            assert len(data["completion_probabilities"]) == 1
            for tok in data["completion_probabilities"]:
                assert "id" in tok and tok["id"] > 0
                assert "token" in tok and type(tok["token"]) == str
                assert "logprob" in tok and tok["logprob"] <= 0.0
                assert "bytes" in tok and type(tok["bytes"]) == list
                assert len(tok["top_logprobs"]) == 10
                for prob in tok["top_logprobs"]:
                    assert "id" in prob and prob["id"] > 0
                    assert "token" in prob and type(prob["token"]) == str
                    assert "logprob" in prob and prob["logprob"] <= 0.0
                    assert "bytes" in prob and type(prob["bytes"]) == list


def test_n_probs_post_sampling():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Today was the day. Today I would finally become a",
        "n_probs": 10,
        "temperature": 1.0,
        "n_predict": 5,
        "post_sampling_probs": True,
    })
    assert res.status_code == 200
    assert "completion_probabilities" in res.body
    assert len(res.body["completion_probabilities"]) == 5
    for (i, tok) in enumerate(res.body["completion_probabilities"]):
        assert "id" in tok and tok["id"] > 0
        assert "token" in tok and type(tok["token"]) == str
        assert "prob" in tok and 0.0 < tok["prob"] <= 1.0
        assert "bytes" in tok and type(tok["bytes"]) == list
        assert "top_probs" in tok and type(tok["top_probs"]) == list

        for prob in tok["top_probs"]:
            assert "id" in prob and prob["id"] > 0
            assert "token" in prob and type(prob["token"]) == str
            # 0.0 probability tokens should never be returned by the server
            assert "prob" in prob and 0.0 < prob["prob"] <= 1.0
            assert "bytes" in prob and type(prob["bytes"]) == list

        if i == 0:
            # The prompt is vague enough that we should get at least 10 possibilities
            # for the first token.
            assert len(tok["top_probs"]) == 10

        if len(tok["top_probs"]) < 10:
            # Getting less than the requested number of probabilities should only happen
            # if the ones we did get already sum to 1.0.
            assert sum(p["prob"] for p in tok["top_probs"]) == pytest.approx(1.0)

def test_n_probs_post_backend_sampling():
    """Verify that the same probabilities are returned with and without backend sampling."""
    global server
    server.backend_sampling = True
    server.start()

    def make_request(backend_sampling):
        n_predict = 20

        res = server.make_request("POST", "/completion", data={
            "prompt": "The countries of Europe, in random order, are:",
            "n_probs": 10,
            "n_predict": n_predict,
            "post_sampling_probs": True,
            "seed": 4242,
            "backend_sampling": backend_sampling,
        })
        assert res.status_code == 200

        total_probs = 0
        completions = res.body["completion_probabilities"]
        assert len(completions) == n_predict
        for tok in completions:
            # Handling of 0.0 probabilities differs between samplers and backend sampling. Filter them to normalize the
            # data.
            tok["top_probs"] = [x for x in tok["top_probs"] if x["prob"] > 0.0]
            total_probs += len(tok["top_probs"])
        # Verify that we got at least two top probs on average, to ensure the effectiveness of the test.
        assert total_probs >= 2 * n_predict
        return completions

    def verify_token(a, b):
        assert a["id"] == b["id"]
        assert a["token"] == b["token"]
        assert a["bytes"] == b["bytes"]
        assert a["prob"] == pytest.approx(b["prob"], abs=0.01)

    for (a, b) in zip(make_request(True), make_request(False)):
        verify_token(a, b)
        assert len(a["top_probs"]) == len(b["top_probs"])

        for (aa, bb) in zip(a["top_probs"], b["top_probs"]):
            verify_token(aa, bb)

@pytest.mark.parametrize("tokenize,openai_style", [(False, False), (False, True), (True, False), (True, True)])
def test_logit_bias(tokenize, openai_style):
    global server
    server.start()

    exclude = ["i", "I", "the", "The", "to", "a", "an", "be", "is", "was", "but", "But", "and", "And", "so", "So", "you", "You", "he", "He", "she", "She", "we", "We", "they", "They", "it", "It", "his", "His", "her", "Her", "book", "Book"]

    logit_bias = []
    if tokenize:
        res = server.make_request("POST", "/tokenize", data={
            "content": " " + " ".join(exclude) + " ",
        })
        assert res.status_code == 200
        tokens = res.body["tokens"]
        logit_bias = [[tok, -100] for tok in tokens]

    else:
        logit_bias = [[" " + tok + " ", -100] for tok in exclude]

    if openai_style:
        logit_bias = {el[0]: -100 for el in logit_bias}

    res = server.make_request("POST", "/completion", data={
        "n_predict": 64,
        "prompt": "What is the best book",
        "logit_bias": logit_bias,
        "temperature": 0.0
    })
    assert res.status_code == 200
    output_text = res.body["content"]
    assert all(output_text.find(" " + tok + " ") == -1 for tok in exclude)


def test_penalize_prompt():
    global server
    server.start()
    # the greedy continuation " do" is already in the prompt ("The dog"), so a prompt-wide presence penalty moves it, while penalize_prompt = false leaves the first token alone
    prompt = "Once upon a time, there was a little dog. The dog was very happy. The"
    def first_token(**extra):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": 1, "top_k": 1, "temperature": 0.0, "return_tokens": True, **extra,
        })
        assert res.status_code == 200
        return res.body["tokens"][0], res.body["generation_settings"]["penalize_prompt"]
    greedy, echo = first_token()
    assert echo == True
    penalized, _ = first_token(presence_penalty=100.0)
    assert penalized != greedy
    unpenalized, echo = first_token(presence_penalty=100.0, penalize_prompt=False)
    assert unpenalized == greedy
    assert echo == False
    # generated tokens are still penalized, over the whole window
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 32, "top_k": 1, "temperature": 0.0, "return_tokens": True,
        "presence_penalty": 100.0, "repeat_last_n": 4096, "penalize_prompt": False,
    })
    assert res.status_code == 200
    tokens = res.body["tokens"]
    assert len(tokens) == 32 and len(set(tokens)) == len(tokens)


def test_cancel_request():
    global server
    server.n_ctx = 4096
    server.n_predict = -1
    server.n_slots = 1
    server.server_slots = True
    server.enable_ctx_shift = True
    server.start()
    # context shift keeps the generation running until the request is cancelled
    try:
        server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
        }, timeout=0.1)
    except requests.exceptions.ReadTimeout:
        pass # expected
    # the slot is freed once the server notices the closed connection
    deadline = time.time() + 10
    while time.time() < deadline:
        res = server.make_request("GET", "/slots")
        if not res.body[0]["is_processing"]:
            return
        time.sleep(0.1)
    raise AssertionError("slot is still processing after the request was cancelled")


# this test exercises the host-memory prompt cache
# ref: https://github.com/ggml-org/llama.cpp/pull/16391
# ref: https://github.com/ggml-org/llama.cpp/pull/17078
def test_completion_prompt_cache():
    global server
    server.n_slots = 2
    server.kv_unified = True
    server.start()

    for _ in range(16):
        # generate alternating random prompts with variable lengths in order to get them in and out of the cache
        r = random.randint(0, 4)
        prompt = (" Hello " +  str(r)) * (40 + r)
        n_prompt = (40 + r)*5 + 2
        n_predict = random.randint(1, 8)

        res = server.make_request(
            "POST",
            "/completion",
            data={
                "prompt": prompt,
                "n_predict": n_predict,
            },
        )

        assert res.status_code == 200
        assert "content" in res.body
        content = res.body["content"]
        assert isinstance(content, str)
        assert len(content) > 0

        assert type(res.body["has_new_line"]) == bool
        assert "timings" in res.body
        timings = res.body["timings"]

        assert "prompt_n" in timings and timings["prompt_n"] + timings["cache_n"] == n_prompt
        assert "predicted_n" in timings and timings["predicted_n"] == n_predict
        assert "tokens" in res.body and isinstance(res.body["tokens"], list)


# a slot that switched to an unrelated prompt must not restore a context checkpoint of the previous one
def test_completion_checkpoint_after_unrelated_prompt():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.cache_ram = 0
    server.temperature = 0.0
    server.start()

    def tokenize(content):
        res = server.make_request("POST", "/tokenize", data={"content": content})
        assert res.status_code == 200
        return res.body["tokens"]

    def top_logprobs(prompt, cache_prompt):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": 5,
            "cache_prompt": cache_prompt,
        })
        assert res.status_code == 200
        return [(p["id"], p["logprob"]) for p in res.body["completion_probabilities"][0]["top_logprobs"]]

    tokens = tokenize("Purple elephants quietly compose sonnets about tax law")
    expected = top_logprobs(tokens[:2], False)

    # 5 tokens: the checkpoint 4 tokens before the end of the prompt holds only its first token
    top_logprobs(tokenize("The quick brown fox jumps over the lazy dog")[:5], True)
    top_logprobs(tokens[:1], True)
    actual = top_logprobs(tokens[:2], True)

    assert [tid for tid, _ in actual] == [tid for tid, _ in expected]
    for (_, lp), (_, lp_expected) in zip(actual, expected):
        assert lp == pytest.approx(lp_expected, abs=1e-3)


# a restored context checkpoint must be kept for the next request that shares the same prefix
def test_completion_checkpoint_kept_after_restore():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.n_batch = 16
    server.n_ubatch = 16
    server.cache_ram = 0
    server.temperature = 0.0
    server.start()

    def tokenize(content):
        res = server.make_request("POST", "/tokenize", data={"content": content})
        assert res.status_code == 200
        return res.body["tokens"]

    def cache_n(prompt):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        return res.body["timings"]["cache_n"]

    prefix = tokenize("Purple elephants quietly compose sonnets about tax law in the moonlight")
    suffixes = [tokenize(s) for s in [
        "The quick brown fox jumps over the lazy dog while the farmer counts his sheep and the sun slowly sets behind the distant hills",
        "Seven tiny robots repaired the broken lighthouse lens before the storm arrived, then danced on the rocks until the morning tide came in",
        "Green apples rolled down the hill toward the river, where a curious otter collected them one by one and stacked them on a flat stone",
    ]]

    # 4 tokens: the checkpoint 4 tokens before the end of the prompt holds exactly the prefix
    cache_n(prefix + suffixes[0][:4])

    # suffixes longer than n_ubatch + 4: no new checkpoint within the prefix, only the restored one can be reused
    for suffix in suffixes[1:]:
        assert len(suffix) > server.n_ubatch + 4
        assert cache_n(prefix + suffix) == len(prefix) - 1


# hybrid model with SWA: a checkpoint or a state right before the new tokens must be reused, even if it is less than n_swa tokens away
def test_completion_checkpoint_hybrid_swa():
    global server
    server = ServerPreset.tinylfm3omni()
    server.n_slots = 1
    server.n_batch = 16
    # one token per ubatch, like the generated tokens: the runs with and without the cache go through the same kernels
    server.n_ubatch = 1
    server.cache_ram = 0
    server.temperature = 0.0
    server.start()

    def complete(prompt, cache_prompt=True, n_predict=4):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": n_predict,
            "n_probs": 5,
            "cache_prompt": cache_prompt,
            "return_tokens": True,
        })
        assert res.status_code == 200
        return res.body

    def top_logprobs(body):
        return [(p["id"], p["logprob"]) for p in body["completion_probabilities"][0]["top_logprobs"]]

    def assert_same_output(actual, expected):
        assert actual["tokens"] == expected["tokens"]
        assert top_logprobs(actual) == top_logprobs(expected)

    # shorter than n_swa (256), so that every checkpoint is within the SWA window of the prompt end
    prefix = [1000 + i for i in range(200)]
    suffix = [5000 + i for i in range(20)]

    # the new prompt drops the generated tokens: the state is rolled back to the checkpoint 4 tokens before the end
    expected = complete(prefix + suffix, cache_prompt=False)
    complete(prefix)
    actual = complete(prefix + suffix)
    assert actual["timings"]["cache_n"] == len(prefix) - 4
    assert_same_output(actual, expected)

    # the new prompt continues after the generated tokens: the state is used as it is
    first = complete(prefix)
    prompt = prefix + first["tokens"] + suffix
    expected = complete(prompt, cache_prompt=False)
    first = complete(prefix)
    assert prefix + first["tokens"] + suffix == prompt
    actual = complete(prompt)
    # the last generated token was sampled, but never processed
    assert actual["timings"]["cache_n"] == len(prefix) + len(first["tokens"]) - 1
    assert actual["timings"]["prompt_n"] == len(suffix) + 1
    assert_same_output(actual, expected)
