"""Draft tokens must not change the grammar mask of a later step (guidance-ai/llguidance#389).

CPU only. Walks real JSON through the grammar the way vLLM does: before each
token, masks are filled for the current state and for a few draft tokens, then
the drafts are undone. Every mask is compared with one from a matcher that
never saw a draft. OLD = accept + rollback on the live matcher, NEW = drafts on
a fork. Usage: test_grammar_rollback_cpu.py MODEL_DIR [seconds]
"""
import json, random, sys, time
import llguidance, torch
import llguidance.torch as lt
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.v1.structured_output.backend_guidance import GuidanceGrammar

tok = MistralTokenizer.from_pretrained(sys.argv[1]).llg_tokenizer
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 40
V = tok.vocab_size
STR = {"type": "string"}
def call(name, props):
    return {"type": "object", "properties": {"name": {"const": name}, "arguments": {"type": "object",
        "properties": props, "required": [], "additionalProperties": False}},
        "required": ["name", "arguments"], "additionalProperties": False}
LIST = {"type": "array", "items": STR}
# Optional arguments: after `{` or `, ` the next one can be a string, a list, a number or an object.
TOOLS = {"read": {"path": STR, "lines": LIST, "to": STR, "n": {"type": "integer"}}, "find": {"a": LIST, "b": STR, "c": LIST, "d": STR},
    "edit": {"path": STR, "new": STR, "tags": LIST, "o": {"type": "object", "additionalProperties": STR}}}
TOOLS["save"] = {"data": {}, "rows": {"type": "array"}, "meta": {"type": "object"}}  # free-form: a list or an object can start at the same place
SCHEMA = {"anyOf": [call(k, v) for k, v in TOOLS.items()]}
G = llguidance.LLMatcher.grammar_from_json_schema(json.dumps(SCHEMA))
rng = random.Random(7)
WORDS = ["a", "ok", "7", "clause 4", 'say "yes"']

def free(depth=0):
    r = rng.random()
    if depth > 2 or r < .4:
        return rng.choice(WORDS + [3, True])
    if r < .7:
        return [free(depth + 1) for _ in range(rng.randint(1, 3))]
    return {rng.choice(WORDS): free(depth + 1) for _ in range(rng.randint(1, 2))}

def document():
    name = rng.choice(list(TOOLS))
    if name == "save":
        return json.dumps({"name": name, "arguments": {"data": free(), "rows": [free(1)], "meta": {"a": free(1)}}})
    value = lambda t: (rng.randint(1, 9) if t["type"] == "integer" else rng.choice(WORDS) if t["type"] == "string"
        else {rng.choice(WORDS): rng.choice(WORDS)} if t["type"] == "object"
        else [rng.choice(WORDS) for _ in range(rng.randint(1, 3))])
    return json.dumps({"name": name, "arguments": {k: value(t) for k, t in TOOLS[name].items() if rng.random() < .6}})

# Real replies, indexed by what they start with, so that a wrong draft is another valid reply.
POOL = [tok.tokenize_str(document()) for _ in range(6000)]
NEXT = {}
for ids in POOL:
    for i in range(len(ids)):
        NEXT.setdefault(tuple(ids[:i]), []).append(ids[i:i + 5])

def new():
    return GuidanceGrammar(ll_matcher=llguidance.LLMatcher(tok, G), ll_tokenizer=tok, vocab_size=V)

def mask(g):
    m = lt.allocate_token_bitmask(1, V)
    g.fill_bitmask(m, 0)
    return m

def drafts_of(m):
    row = m[0]
    out = []
    for _ in range(4):
        w = rng.randrange(len(row)); v = int(row[w]) & 0xFFFFFFFF
        if v:
            out.append(w * 32 + rng.choice([b for b in range(32) if v >> b & 1]))
    return out

def probe(g, first, fork):
    h = g.fork() if fork else g
    n = 0
    for t in first:
        if h.is_terminated() or not h.accept_tokens("r", [t]):
            break
        n += 1
        mask(h)
    if n and not fork:
        h.rollback(n)

# The library's own report, to know whether this version has the fault at all.
bt = llguidance.LLTokenizer("byte")
gr = 'start: "a" middle "b" | "x" middle "c"\nmiddle: /[0-9]+/'
m1, m2 = llguidance.LLMatcher(bt, gr, log_level=0), llguidance.LLMatcher(bt, gr, log_level=0)
m1.consume_tokens(list(b"a1")); m1.compute_bitmask(); m1.rollback(2); m1.consume_tokens(list(b"x1")); m2.consume_tokens(list(b"x1"))
print("library has the fault:", m1.compute_bitmask() != m2.compute_bitmask())

has_fork = hasattr(GuidanceGrammar, "fork")
bad = {"old": 0, "new": 0}; blocked = dict(bad); steps = 0; forktime = 0.0; example = None
end = time.time() + budget
while time.time() < end:
    ids = rng.choice(POOL)
    ref, old, new_ = new(), new(), new()
    i = 0
    while i < len(ids):
        want = mask(ref)
        got = {"old": mask(old)}
        if has_fork:
            got["new"] = mask(new_)
        for k, m in got.items():
            if not torch.equal(m, want):
                bad[k] += 1
                example = example or (k, tok.decode_str(ids[:i]), "next", tok.decode_str(ids[i:i + 1]), "blocked" if not int(m[0][ids[i] // 32]) >> (ids[i] % 32) & 1 else "allowed")
                blocked[k] += not int(m[0][ids[i] // 32]) >> (ids[i] % 32) & 1
        d = rng.choice(NEXT[tuple(ids[:i])]) if rng.random() < .8 else drafts_of(want)
        d = d[:rng.randint(2, 5)]
        probe(old, d, False)
        if has_fork:
            t0 = time.perf_counter(); new_.fork(); forktime += time.perf_counter() - t0
            probe(new_, d, True)
        steps += 1
        same = next((j for j, t in enumerate(d) if i + j >= len(ids) or t != ids[i + j]), len(d))
        step = list(ids[i:i + same + 1])  # accepted drafts and one token of the model's own
        for g in [ref, old] + ([new_] if has_fork else []):
            assert g.accept_tokens("r", step)
        i += len(step)
print(f"llguidance {llguidance.__version__ if hasattr(llguidance,'__version__') else '?'} steps {steps} wrong masks: old {bad['old']}"
      + (f", new {bad['new']}, fork {forktime/steps*1e6:.0f} us" if has_fork else "") + f"; right next token blocked {blocked}; first {example}")
sys.exit(bad["new"] if has_fork else 0)
