"""Tool calls whose argument is free-form JSON: does the server deliver exactly the asked data? usage: toolfree.py [n] [parallel]"""
import json,os,random,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
H=os.environ.get("MHOST","10.0.0.1:8895"); N=int(sys.argv[1]) if len(sys.argv)>1 else 48; PAR=int(sys.argv[2]) if len(sys.argv)>2 else 4
W="tower floor area rent tenant unit phase budget owner note الدور المساحة الإيجار المالك".split()
TOOLS=[{"type":"function","function":{"name":"save_record","description":"Save a record. data may be any JSON.","parameters":{"type":"object","properties":{"name":{"type":"string"},"data":{}},"required":["name","data"]}}},
 {"type":"function","function":{"name":"append_rows","description":"Append rows to a sheet.","parameters":{"type":"object","properties":{"sheet":{"type":"string"},"rows":{"type":"array","items":{}}},"required":["sheet","rows"]}}},
 {"type":"function","function":{"name":"write_cell","description":"Write one cell.","parameters":{"type":"object","properties":{"cell":{"type":"string"},"value":{"description":"Value to write (string, number, or formula)"}},"required":["cell","value"]}}}]
def call(b):
    q=urllib.request.Request(f"http://{H}/v1/chat/completions",json.dumps(b).encode(),{"content-type":"application/json"})
    if not b.get("stream"): return json.load(urllib.request.urlopen(q,timeout=180))["choices"][0]["message"].get("tool_calls") or []
    c={}
    for l in urllib.request.urlopen(q,timeout=180):
        if not l.startswith(b"data: {"): continue
        for x in (json.loads(l[6:])["choices"] or [{}])[0].get("delta",{}).get("tool_calls") or []:
            e=c.setdefault(x["index"],{"function":{"name":"","arguments":""}}); f=x.get("function") or {}
            e["function"]["name"]+=f.get("name") or ""; e["function"]["arguments"]+=f.get("arguments") or ""
    return list(c.values())
def val(r,d):
    k=r.random()
    if d and k<.3: return {r.choice(W)+str(r.randint(1,9)):val(r,d-1) for _ in range(r.randint(1,4))}
    if d and k<.6: return [val(r,d-1) for _ in range(r.randint(0,4))]
    if k<.75: return r.randint(-999,999999)
    if k<.82: return round(r.random()*1000,2)
    if k<.88: return r.choice([True,False,None])
    return " ".join(r.choice(W) for _ in range(r.randint(1,4)))
def one(i):
    r=random.Random(1000+i)
    if i%6==2: fn,want="write_cell",{"cell":f"B{i}","value":[r.randint(1,999999),round(r.random()*1000,2),"=SUM(B1:B9)","00123","total",None,True][i//6%7]}
    elif i%2: fn,want="save_record",{"name":f"record {i}","data":[val(r,3) for _ in range(3)] if i%4==1 else {f"k{j}":val(r,3) for j in range(4)}}
    else: fn,want="append_rows",{"sheet":f"Sheet {i}","rows":[val(r,2) for _ in range(5)]}
    q=f"Call {fn} once with exactly these arguments, changing nothing:\n"+json.dumps(want,ensure_ascii=False,indent=2 if i%3==0 else None)
    b={"model":"mistral-5-flash","messages":[{"role":"user","content":q}],"tools":TOOLS,"tool_choice":["auto","required"][i%5==0],"temperature":0,"max_tokens":4000,"reasoning_effort":"low","stream":i%4>1}
    try:
        c=call(b)
        if len(c)!=1 or c[0]["function"]["name"]!=fn: return i,"no single call",""
        a=c[0]["function"]["arguments"]
        try: got=json.loads(a)
        except Exception: return i,"broken JSON",a[-160:]
        return (i,"ok","") if json.dumps(got,sort_keys=True)==json.dumps(want,sort_keys=True) else (i,"values differ",json.dumps(got,ensure_ascii=False)[:300]+" WANT "+json.dumps(want,ensure_ascii=False)[:300])
    except Exception as e: return i,"request failed",repr(e)[:200]
t=time.time(); R=list(ThreadPoolExecutor(PAR).map(one,range(N))); n={}
for i,s,x in R:
    n[s]=n.get(s,0)+1
    if s!="ok": print(i,s,x[:600])
print("TOOLFREE",n,f"{time.time()-t:.0f}s")
