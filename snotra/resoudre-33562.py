"""Résout les 8 conflits du cherry-pick de ggml-org#33562 (a537382b) sur b12966 + pr-set Unsloth + #34964,
selon la résolution décrite le 20/12 (binaire-33562.md) : on garde le code du PR, on écarte le mécanisme
« donor » amont et les tests amont absents de notre base."""
import re
import sys

CONFLICT = re.compile(r"<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)


def resolve(path, choosers):
    text = open(path, encoding="utf-8").read()
    blocks = CONFLICT.findall(text)
    if not blocks and "<<<<<<<" not in text:
        print(f"{path}: déjà résolu")
        return
    if len(blocks) != len(choosers):
        sys.exit(f"{path}: {len(blocks)} conflits, {len(choosers)} attendus")
    it = iter(choosers)
    text = CONFLICT.sub(lambda m: next(it)(m.group(1), m.group(2)), text)
    open(path, "w", encoding="utf-8").write(text)


def drop(theirs, *pieces):
    for piece in pieces:
        if piece not in theirs:
            sys.exit(f"morceau introuvable : {piece[:60]!r}")
        theirs = theirs.replace(piece, "", 1)
    return theirs


def between(theirs, start, end):
    """retire de `start` (inclus) à `end` (exclu)"""
    i = theirs.index(start)
    j = theirs.index(end, i)
    return theirs[:i] + theirs[j:]


resolve("tools/server/server-slot-sched.h", [
    lambda ours, theirs: drop(theirs,
        "    // the slot runs a task whose prompt a new task can copy, see select_donor()\n    bool can_donate = false;\n\n",
        "    // tokens of the task that are processed, -1 if the task has not started yet\n    int32_t n_task_done = -1;\n"),
    lambda ours, theirs: between(theirs, "    // id_slot: the slot of the task\n", "    // the KV cache is full"),
])

resolve("tools/server/server-slot-sched.cpp", [
    lambda ours, theirs: between(theirs, "int32_t server_prompt::get_shareable_prefix", "// can the request of this slot"),
])

resolve("tools/server/server-context.cpp", [
    lambda ours, theirs: between(theirs, "    // the slot waits for the task of another slot", "    // KV preemption: tokens to recompute"),
    lambda ours, theirs: theirs,
    lambda ours, theirs: drop(theirs, "        start_waiting_slots();\n"),
])


def register(ours, theirs):
    ours = ours.replace(
        '    t.test("server_prompt_reuse", test_server_prompt_reuse);\n',
        '    t.test("server_prompt_reuse", test_server_prompt_reuse);\n'
        '    t.test("server_slot_sched_paused", test_server_slot_sched_paused);\n', 1)
    ours = ours.replace(
        '    t.test("server_response_terminate", test_server_response_terminate);\n',
        '    t.test("server_response_terminate", test_server_response_terminate);\n'
        '    t.test("server_queue_deferred_order", test_server_queue_deferred_order);\n', 1)
    assert ours.count("test_server_slot_sched_paused);") == 1 and ours.count("test_server_queue_deferred_order);") == 1
    return ours


resolve("tests/test-server-component.cpp", [
    lambda ours, theirs: between(theirs, "static void test_responses_tool_output_items", "static void test_server_slot_sched_paused"),
    register,
])
print("8 conflits résolus")
