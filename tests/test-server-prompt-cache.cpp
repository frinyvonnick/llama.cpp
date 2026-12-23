// SPDX-License-Identifier: AGPL-3.0-only
//
// server_prompt_cache::alloc with LLAMA_SERVER_CACHE_CKPT_TRIM and LLAMA_SERVER_CACHE_KEEP_NEXT (both default off).
// the switches are read into ckpt_trim / keep_next when the cache is built; this test sets the fields directly,
// so the off path (today's behaviour) and the on path are checked in one process. no model required.

#include "testing.h"

#include "../tools/server/server-common.h"
#include "../tools/server/server-slot-sched.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

// sizes are in bytes: limit_size is set directly instead of through the MiB constructor argument
static server_prompt make_prompt(int n_tokens, int first_token, const std::vector<size_t> & ckpt_sizes) {
    llama_tokens tokens;
    for (int i = 0; i < n_tokens; ++i) {
        tokens.push_back(first_token + i);
    }

    server_prompt prompt;
    prompt.tokens = server_tokens(tokens, false);

    for (size_t i = 0; i < ckpt_sizes.size(); ++i) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = (int64_t) i; // marks the checkpoint's age: 0 = oldest
        ckpt->pos_min  = 0;
        ckpt->pos_max  = 0;
        ckpt->data_tgt.resize(ckpt_sizes[i]);
        prompt.checkpoints.push_back(ckpt);
    }

    return prompt;
}

static server_prompt_cache make_cache(size_t limit_bytes, bool ckpt_trim, bool keep_next) {
    server_prompt_cache cache(0, 0);
    cache.limit_size = limit_bytes;
    cache.ckpt_trim  = ckpt_trim;
    cache.keep_next  = keep_next;
    return cache;
}

static void test_ckpt_trim(testing & t) {
    // state 100 + checkpoints 3 x 60 = 280 > 200
    const auto prompt = make_prompt(50, 1000, { 60, 60, 60 });

    {
        auto cache = make_cache(200, false, false);
        t.assert_true("off: over-limit prompt is not cached", cache.alloc(prompt, 100, 0) == nullptr);
        t.assert_equal("off: cache stays empty", (size_t) 0, cache.states.size());
    }
    {
        auto cache = make_cache(200, true, false);
        const auto * cur = cache.alloc(prompt, 100, 0);
        t.assert_true("on: prompt is cached", cur != nullptr);
        if (cur != nullptr) {
            t.assert_equal("on: one checkpoint kept", (size_t) 1, cur->prompt.checkpoints.size());
            t.assert_equal("on: the newest is kept", (int64_t) 2, cur->prompt.checkpoints.front()->n_tokens);
            t.assert_true("on: entry fits", cache.size() <= cache.limit_size);
            t.assert_equal("on: tokens unchanged", (size_t) 50, cur->prompt.tokens.size());
        }
        t.assert_equal("on: the source prompt keeps all checkpoints", (size_t) 3, prompt.checkpoints.size());
    }
    {
        // the state alone does not fit: not cached either way
        auto cache = make_cache(90, true, false);
        t.assert_true("on: state over the limit is not cached", cache.alloc(prompt, 100, 0) == nullptr);
    }
    {
        // fits without trimming: all checkpoints kept, same as off
        auto cache = make_cache(400, true, false);
        const auto * cur = cache.alloc(prompt, 100, 0);
        t.assert_true("on, fits: cached", cur != nullptr && cur->prompt.checkpoints.size() == 3);
    }
    {
        // no limit: nothing trimmed
        auto cache = make_cache(0, true, false);
        const auto * cur = cache.alloc(prompt, 100, 0);
        t.assert_true("on, no limit: cached with all checkpoints", cur != nullptr && cur->prompt.checkpoints.size() == 3);
    }
}

static void test_keep_next(testing & t) {
    // A: a long agent prompt (state 150), H: a short helper prompt (state 100), limit 200: only one fits
    const auto agent  = make_prompt(1000, 1, {});
    const auto helper = make_prompt(10, 100000, {});

    {
        auto cache = make_cache(200, false, false);
        cache.alloc(agent, 150, 0);
        t.assert_true("off: helper is cached", cache.alloc(helper, 100, 0) != nullptr);
        t.assert_equal("off: agent evicted", (size_t) 1, cache.states.size());
        t.assert_equal("off: only the helper is left", 10, cache.states.front().prompt.n_tokens());
    }
    {
        auto cache = make_cache(200, false, true);
        cache.alloc(agent, 150, 0);
        cache.keep = &cache.states.front();
        t.assert_true("on: helper is not cached", cache.alloc(helper, 100, 0) == nullptr);
        t.assert_equal("on: agent kept", (size_t) 1, cache.states.size());
        t.assert_equal("on: agent kept (tokens)", 1000, cache.states.front().prompt.n_tokens());
    }
    {
        // A then B in the cache, limit 250: the save of H must evict one of them
        const auto other = make_prompt(20, 200000, {});

        auto off = make_cache(250, false, false);
        off.alloc(agent, 150, 0);
        off.alloc(other, 40, 0);
        off.alloc(helper, 100, 0);
        t.assert_equal("off: oldest (agent) evicted first", 20, off.states.front().prompt.n_tokens());

        auto on = make_cache(250, false, true);
        on.alloc(agent, 150, 0);
        on.alloc(other, 40, 0);
        on.keep = &on.states.front();
        t.assert_true("on: helper cached", on.alloc(helper, 100, 0) != nullptr);
        t.assert_equal("on: two entries", (size_t) 2, on.states.size());
        t.assert_equal("on: agent kept", 1000, on.states.front().prompt.n_tokens());
        t.assert_equal("on: helper stored", 10, on.states.back().prompt.n_tokens());
    }
    {
        // the protected entry is shorter than the prompt being saved: the protected one goes
        const auto small = make_prompt(10, 300000, {});
        auto cache = make_cache(200, false, true);
        cache.alloc(small, 150, 0);
        cache.keep = &cache.states.front();
        t.assert_true("on: longer prompt cached", cache.alloc(agent, 100, 0) != nullptr);
        t.assert_equal("on: shorter protected entry evicted", (size_t) 1, cache.states.size());
        t.assert_equal("on: longer prompt stored", 1000, cache.states.front().prompt.n_tokens());
        t.assert_true("on: keep cleared once evicted", cache.keep == nullptr);
    }
}

static void test_both(testing & t) {
    // the agent loop that motivated the switches: the agent prompt only fits with its checkpoints trimmed, and a
    // helper request saved between two agent turns must not push it out
    const auto agent  = make_prompt(1000, 1, { 60, 60, 60 });
    const auto helper = make_prompt(10, 100000, {});

    for (int arm = 0; arm < 4; ++arm) {
        const bool trim = arm & 1;
        const bool keep = arm & 2;

        auto cache = make_cache(250, trim, keep);
        cache.alloc(agent, 150, 0);
        if (keep && !cache.states.empty()) {
            cache.keep = &cache.states.front();
        }
        cache.alloc(helper, 100, 0);
        cache.keep = nullptr;

        bool agent_cached = false;
        for (const auto & s : cache.states) {
            agent_cached = agent_cached || s.prompt.n_tokens() == 1000;
        }
        t.assert_equal("agent prompt survives (trim=" + std::to_string(trim) + ", keep=" + std::to_string(keep) + ")",
                trim && keep, agent_cached);
    }
}

static void test_env(testing & t) {
    // run in this order: each setenv is read by the next make_cache
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", nullptr);
    set_env("LLAMA_SERVER_CACHE_KEEP_NEXT", nullptr);
    set_env("LLAMA_SERVER_CACHE_HYBRID_KEEP", nullptr);
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("unset: both off", !cache.ckpt_trim && !cache.keep_next);
    }
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", "0");
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("=0: off", !cache.ckpt_trim);
    }
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", "1");
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("trim only", cache.ckpt_trim && !cache.keep_next);
    }
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", nullptr);
    set_env("LLAMA_SERVER_CACHE_HYBRID_KEEP", "1");
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("hybrid keep: both on", cache.ckpt_trim && cache.keep_next);
    }
    set_env("LLAMA_SERVER_CACHE_HYBRID_KEEP", nullptr);
}

// a recurrent checkpoint after n_tokens tokens holds the state at the position n_tokens - 1
static std::shared_ptr<common_prompt_checkpoint> make_checkpoint(int64_t n_tokens, int id_task) {
    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->n_tokens = n_tokens;
    ckpt->id_task  = id_task;
    ckpt->pos_min  = (llama_pos) n_tokens - 1;
    ckpt->pos_max  = (llama_pos) n_tokens - 1;
    return ckpt;
}

static server_prompt make_prompt_with_checkpoints(int n_system, const std::vector<int64_t> & ckpt_n_tokens) {
    server_prompt prompt;
    prompt.n_system = n_system;
    for (size_t i = 0; i < ckpt_n_tokens.size(); ++i) {
        prompt.checkpoints.push_back(make_checkpoint(ckpt_n_tokens[i], (int) i + 1));
    }
    return prompt;
}

static std::vector<int64_t> checkpoint_n_tokens(const server_prompt & prompt) {
    std::vector<int64_t> res;
    for (const auto & ckpt : prompt.checkpoints) {
        res.push_back(ckpt->n_tokens);
    }
    return res;
}

static void test_system_checkpoint(testing & t) {
    const int32_t n_max    = 8;
    const int32_t min_step = 1024;
    const int     id_task  = 100;

    {
        // full list, the system checkpoint is the oldest: the next oldest goes instead
        auto prompt = make_prompt_with_checkpoints(1000, { 1000, 3000, 5000, 7000, 9000, 11000, 13000, 15000 });
        t.assert_equal("found at the end of the system prompt", (int64_t) 1000, prompt.get_system_checkpoint()->n_tokens);

        const auto erased = prompt.make_room_for_checkpoint(n_max, min_step, id_task);
        t.assert_equal("one erased", (size_t) 1, erased.size());
        t.assert_equal("room for one more", (size_t) n_max - 1, prompt.checkpoints.size());
        t.assert_equal("the system checkpoint stays", (int64_t) 1000, prompt.checkpoints.front()->n_tokens);
        t.assert_equal("the next oldest is erased", (int64_t) 3000, erased.empty() ? -1 : erased.front().ckpt->n_tokens);
    }
    {
        // an earlier checkpoint within min_step: the system checkpoint is not erased as too close to it
        auto prompt = make_prompt_with_checkpoints(1000, { 500, 1000, 3000, 5000, 7000, 9000, 11000, 13000 });
        prompt.make_room_for_checkpoint(n_max, min_step, id_task);
        const auto kept = checkpoint_n_tokens(prompt);
        t.assert_true("too close: the system checkpoint stays", std::find(kept.begin(), kept.end(), 1000) != kept.end());
        t.assert_true("too close: room for one more", kept.size() < (size_t) n_max);
    }
    {
        // a single place: it cannot be kept for the system prompt
        auto prompt = make_prompt_with_checkpoints(1000, { 1000 });
        prompt.make_room_for_checkpoint(1, min_step, id_task);
        t.assert_equal("n_max 1: erased", (size_t) 0, prompt.checkpoints.size());
    }
    {
        // the system prompt is not known: the oldest goes, as before
        auto prompt = make_prompt_with_checkpoints(-1, { 1000, 3000, 5000, 7000, 9000, 11000, 13000, 15000 });
        t.assert_true("unknown system prompt: none", prompt.get_system_checkpoint() == nullptr);
        prompt.make_room_for_checkpoint(n_max, min_step, id_task);
        t.assert_equal("unknown system prompt: the oldest is erased", (int64_t) 3000, prompt.checkpoints.front()->n_tokens);
    }
}

// the case of 23/12: a conversation goes on for 12 turns, then a new one starts with the same system prompt
static void test_new_conversation_resumes_at_system_prompt(testing & t) {
    const int32_t n_max      = 8;
    const int32_t min_step   = 1024;
    const int     n_system   = 1000;
    const int     n_turn     = 2000;
    const int     n_turns    = 12;
    const int     n_new_tail = 3; // the new conversation shares the start of the first user message

    server_prompt prompt;
    prompt.n_system = n_system;
    for (int turn = 0; turn < n_turns; ++turn) {
        // one checkpoint at the start of each turn's user message, the first one at the end of the system prompt
        prompt.make_room_for_checkpoint(n_max, min_step, turn + 1);
        prompt.checkpoints.push_back(make_checkpoint(n_system + (int64_t) turn * n_turn, turn + 1));
    }

    llama_tokens tokens;
    const int n_cached = n_system + n_turns * n_turn;
    for (int i = 0; i < n_cached; ++i) {
        tokens.push_back(i);
    }
    prompt.tokens = server_tokens(tokens, false);

    const int32_t n_prefix = n_system + n_new_tail;
    const llama_pos pos_min_live = n_cached - 1;
    const auto reuse = prompt.get_reuse(n_prefix, true, 0, pos_min_live);

    t.assert_true("a checkpoint is restored", reuse.ckpt != nullptr);
    t.assert_equal("at the end of the system prompt", (int64_t) n_system, reuse.ckpt ? reuse.ckpt->n_tokens : -1);
    t.assert_equal("the system prompt is not processed again", (int32_t) n_system, reuse.n_past);
}

static void test_ckpt_trim_keeps_system_checkpoint(testing & t) {
    // state 100 + checkpoints 4 x 60 = 340 > 300: one checkpoint goes
    auto prompt = make_prompt(50, 1000, { 60, 60, 60, 60 });
    prompt.n_system = 0; // the oldest checkpoint (n_tokens 0) is at the end of the system prompt

    auto cache = make_cache(300, true, false);
    const auto * cur = cache.alloc(prompt, 100, 0);
    t.assert_true("cached", cur != nullptr);
    if (cur != nullptr) {
        const auto kept = checkpoint_n_tokens(cur->prompt);
        t.assert_equal("three kept", (size_t) 3, kept.size());
        t.assert_true("the system checkpoint is kept", !kept.empty() && kept.front() == 0);
        t.assert_true("the next oldest goes", std::find(kept.begin(), kept.end(), 1) == kept.end());
        t.assert_true("entry fits", cache.size() <= cache.limit_size);
    }
}

static void test_reuse_summary(testing & t) {
    t.assert_equal("restored checkpoint",
            std::string("prompt reuse: n_prompt = 44235, n_cached = 96258, n_prefix = 42400, n_ckpt = 42329, n_past = 42329, n_process = 1906"),
            server_prompt_reuse_summary(44235, 96258, 42400, 42329, 42329));
    t.assert_equal("nothing reused",
            std::string("prompt reuse: n_prompt = 44235, n_cached = 0, n_prefix = 0, n_ckpt = -1, n_past = 0, n_process = 44235"),
            server_prompt_reuse_summary(44235, 0, 0, -1, 0));
}

// the case of 23/12 14:01: a new conversation reused 23 429 tokens of an entry of 48 031 tokens, the entry left the
// cache and its own conversation processed 48 076 tokens again (Snotra, local)
static void test_take(testing & t) {
    {
        auto cache = make_cache(0, false, false);
        cache.states.push_back({ make_prompt(48, 1, { 10, 10 }), {} });

        const auto prompt = cache.take(cache.states.begin(), 23, false);
        t.assert_equal("partial: the slot gets the whole cached prompt", 48, prompt.n_tokens());
        t.assert_equal("partial: the slot gets the checkpoints", (size_t) 2, prompt.checkpoints.size());
        t.assert_equal("partial: the entry stays in the cache", (size_t) 1, cache.states.size());
        if (!cache.states.empty()) {
            t.assert_equal("partial: the entry keeps its tokens", 48, cache.states.front().prompt.n_tokens());
            t.assert_equal("partial: the entry keeps its checkpoints", (size_t) 2, cache.states.front().prompt.checkpoints.size());
        }
    }
    {
        auto cache = make_cache(0, false, false);
        cache.states.push_back({ make_prompt(48, 1, { 10, 10 }), {} });

        const auto prompt = cache.take(cache.states.begin(), 48, false);
        t.assert_equal("whole: the slot gets the cached prompt", 48, prompt.n_tokens());
        t.assert_equal("whole: the slot gets the checkpoints", (size_t) 2, prompt.checkpoints.size());
        t.assert_equal("whole: the entry leaves the cache", (size_t) 0, cache.states.size());
    }
    {
        // the conversation the entry was saved for comes back with a slightly different end: no stale copy
        auto cache = make_cache(0, false, false);
        cache.states.push_back({ make_prompt(100, 1, {}), {} });

        const auto prompt = cache.take(cache.states.begin(), 98, false);
        t.assert_equal("98 %: the slot gets the cached prompt", 100, prompt.n_tokens());
        t.assert_equal("98 %: the entry leaves the cache", (size_t) 0, cache.states.size());
    }
    {
        auto cache = make_cache(0, false, false);
        cache.states.push_back({ make_prompt(100, 1, {}), {} });

        cache.take(cache.states.begin(), 49, false);
        t.assert_equal("49 %: the entry stays in the cache", (size_t) 1, cache.states.size());
    }
    {
        // the disk cache keeps its file, a RAM copy would push newer entries out
        auto cache = make_cache(0, false, false);
        cache.states.push_back({ make_prompt(100, 1, {}), {} });

        const auto prompt = cache.take(cache.states.begin(), 49, true);
        t.assert_equal("from disk, partial: the slot gets the cached prompt", 100, prompt.n_tokens());
        t.assert_equal("from disk, partial: the entry leaves the RAM", (size_t) 0, cache.states.size());
    }
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("ckpt_trim", test_ckpt_trim);
    t.test("keep_next", test_keep_next);
    t.test("both",      test_both);
    t.test("env",       test_env);
    t.test("system_checkpoint",            test_system_checkpoint);
    t.test("new_conversation_resumes",     test_new_conversation_resumes_at_system_prompt);
    t.test("ckpt_trim_keeps_system",       test_ckpt_trim_keeps_system_checkpoint);
    t.test("reuse_summary",                test_reuse_summary);
    t.test("take",                         test_take);

    return t.summary();
}
