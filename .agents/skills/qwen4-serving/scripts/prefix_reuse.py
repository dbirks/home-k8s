import json, time, urllib.request, re, random
B="http://127.0.0.1:18466"
def metric():
    t=urllib.request.urlopen(B+"/metrics").read().decode()
    g=lambda n: sum(float(m) for m in re.findall(rf'^{n}(?:{{[^}}]*}})? ([0-9.e+]+)$', t, re.M))
    return g("vllm:prefix_cache_hits_total"), g("vllm:prefix_cache_queries_total")
def ttft(prompt):
    body={"model":"qwen4-35b-a3b","max_tokens":1,"reasoning_effort":"none","stream":True,"messages":[{"role":"user","content":prompt}]}
    t=time.time(); r=urllib.request.urlopen(urllib.request.Request(B+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}))
    for line in r:
        if b'"content"' in line: break
    dt=time.time()-t; r.read(); return dt
rnd=random.Random(7)
base="\n".join(f"file{i}.py line {j}: x_{rnd.randint(0,99999)} = compute({j})" for i in range(60) for j in range(60))  # ~50K tokens agent context
for label, p in [("cold", base+"\nQ1: summarize."), ("same prefix, new question", base+"\nQ2: list files."), ("prefix + 700 new tokens", base+"\n"+"edit: "*350+"\nQ3: what changed?")]:
    h0,q0=metric(); dt=ttft(p); h1,q1=metric()
    print(f"{label:28s} TTFT {dt:5.2f}s  hit {int(h1-h0)}/{int(q1-q0)} tokens")
