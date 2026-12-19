import json, sys, time, random, urllib.request
base, target = sys.argv[1], int(sys.argv[2])  # target prompt tokens (approx)
random.seed(7)
words = "the river bends past old stone mills where farmers bring grain each autumn and children watch boats drift slowly downstream".split()
# ~1.3 tokens/word for this filler; build paragraphs
needles = {f"KEY-{i}": f"{random.randint(100000,999999)}" for i in range(5)}
n_words = int(target / 1.3)
paras, per = [], 200
for i in range(n_words // per):
    paras.append(" ".join(random.choice(words) for _ in range(per)) + ".")
for j, (k, v) in enumerate(needles.items()):
    pos = int(len(paras) * (j + 0.5) / 5)
    paras.insert(pos, f"Important: the secret value for {k} is {v}.")
q = "List the secret value for each of KEY-0, KEY-1, KEY-2, KEY-3, KEY-4 as KEY=value lines, nothing else."
body = json.dumps({"model": sys.argv[3], "messages": [{"role": "user", "content": "\n".join(paras) + "\n\n" + q}],
                   "max_tokens": 200, "temperature": 0, "reasoning_effort": __import__("os").environ.get("NEEDLE_EFFORT", "none")}).encode()
t0 = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3600))
out = r["choices"][0]["message"]["content"]
hits = sum(v in out for v in needles.values())
print(f"prompt {r['usage']['prompt_tokens']} tok, {time.time()-t0:.0f}s, needles {hits}/5")
print(out[:400])
