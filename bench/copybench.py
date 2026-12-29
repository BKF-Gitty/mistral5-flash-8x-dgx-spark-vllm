"""Speed and exactness on replies that repeat the prompt: one user, temperature 0.

  MHOST=10.0.0.1:8895 python3 copybench.py [--out FILE.json] [--rounds 1]

Each edit has one right answer, made here by the same edit in Python, so a copying fault shows as a wrong word.
`new` tasks are fresh writing and must not get slower. Nobody else may use the server meanwhile.
"""
import argparse, difflib, json, os, re, time, urllib.request

EN = [("Term", "This Agreement starts on 1 March 2026 and continues for 36 months unless a Party ends it earlier under clause 9."),
 ("Fees", "The Client shall pay the Supplier EUR 48,750 each month within 30 days of a valid invoice. Late sums carry no interest."),
 ("Services", "The Supplier shall provide the services in Schedule 1 with reasonable skill and care and shall keep a written log of each visit."),
 ("Staff", "The Supplier shall name one site manager. The Supplier may replace the site manager on 14 days' written notice to the Client."),
 ("Confidentiality", "Each Party shall keep the other Party's information secret for 5 years after this Agreement ends and use it only to perform this Agreement."),
 ("Liability", "The Supplier's total liability in any year is limited to EUR 585,000, except for death, injury or fraud."),
 ("Insurance", "The Supplier shall hold public liability insurance of at least EUR 2,000,000 and send the Client a certificate every January."),
 ("Records", "The Supplier shall keep records for 7 years and let the Client inspect them on 5 working days' notice."),
 ("Ending", "A Party may end this Agreement on 60 days' written notice, or at once if the other Party is insolvent."),
 ("Notices", "Notices must be in writing and sent to the address on the first page. A notice sent by courier takes effect on delivery."),
 ("Changes", "A change to this Agreement binds the Parties only if both sign it. The Supplier shall not start changed work before signature."),
 ("Law", "The laws of the Supplier's country govern this Agreement and the courts of its capital decide any dispute.")]
AR = [("المدة", "تبدأ هذه الاتفاقية في 1 مارس 2026 وتستمر لمدة 36 شهراً ما لم ينهها أحد الطرفين قبل ذلك وفقاً للبند 9."),
 ("الأتعاب", "يدفع العميل للمورد مبلغ 48,750 يورو شهرياً خلال 30 يوماً من استلام فاتورة صحيحة."),
 ("الخدمات", "يقدم المورد الخدمات الواردة في الملحق 1 بمهارة وعناية معقولتين ويحتفظ بسجل مكتوب لكل زيارة."),
 ("السرية", "يحافظ كل طرف على سرية معلومات الطرف الآخر لمدة 5 سنوات بعد انتهاء هذه الاتفاقية."),
 ("المسؤولية", "لا تتجاوز مسؤولية المورد الإجمالية في أي سنة مبلغ 585,000 يورو."),
 ("الإنهاء", "يجوز لأي طرف إنهاء هذه الاتفاقية بإشعار كتابي مدته 60 يوماً."),
 ("القانون", "تخضع هذه الاتفاقية لأنظمة بلد المورد وتختص محاكم عاصمته بأي نزاع.")]
doc = lambda cs: "\n\n".join(f"{i}. {t}\n{b}" for i, (t, b) in enumerate(cs, 1))
E, A = doc(EN), doc(AR)
code = "\n".join(f"def step_{i}(rows, limit={i * 7 + 3}):\n    total = 0\n    for row in rows:\n        if row['kind'] == {i}:\n            total += row['value']\n    return min(total, limit)\n" for i in range(1, 13)).strip()
ONLY = " Return the whole text with nothing else changed, and no comment before or after it.\n\n"
EDITS = [("contract, one figure", "Change the notice period for ending the agreement from 60 days to 90 days." + ONLY + E, E.replace("on 60 days'", "on 90 days'")),
 ("contract, one name", "Replace the word Supplier with Contractor everywhere." + ONLY + E, E.replace("Supplier", "Contractor")),
 ("contract, one clause out", "Quote clause 6 and clause 7 in full, numbered as they are, with one empty line between them and nothing else.\n\n" + E, "\n\n".join(E.split("\n\n")[5:7])),
 ("Arabic, one figure", "غيّر مدة إشعار الإنهاء من 60 يوماً إلى 90 يوماً. أعد النص كاملاً دون أي تغيير آخر ودون أي تعليق.\n\n" + A, A.replace("60 يوماً", "90 يوماً")),
 ("code, one rename", "Rename the function step_7 to final_step. Return the whole file as plain text without a code fence, nothing else changed.\n\n" + code, code.replace("step_7", "final_step"))]
NEW = [("new, letter", "Write a letter of about 300 words to a tenant about planned lift repairs.", None),
 ("new, Arabic memo", "اكتب مذكرة من نحو 300 كلمة عن أهمية السلامة في مواقع البناء.", None)]

ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--rounds", type=int, default=1); a = ap.parse_args()
base = "http://" + os.environ["MHOST"]
def ask(text, limit):
    body = {"model": "mistral-5-flash", "messages": [{"role": "user", "content": text}], "temperature": 0, "stream": True,
            "max_tokens": limit, "reasoning_effort": "low",
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out, first, last, n, n0 = "", None, None, 0, 0
    for line in urllib.request.urlopen(r, timeout=300):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:]); n = (d.get("usage") or {}).get("completion_tokens", n)
        for c in d["choices"]:
            piece = c["delta"].get("content") or ""
            if piece:
                last = time.time(); out += piece
                if first is None: first, n0 = last, n
    return out, n - n0, (n - n0) / max(last - first, 1e-6)  # the answer only, without the thinking before it
res = []
for r in range(a.rounds):
    for name, q, want in EDITS + NEW:
        out, n, speed = ask(q, 3500 if want else 1800)
        clean = lambda s: re.sub(r"[ \t]+\n", "\n", re.sub(r"^```\w*\n|\n```$", "", s.strip())).strip()
        wrong = None
        if want is not None:
            g, w = clean(out).split(), clean(want).split()
            wrong = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, g, w, False).get_opcodes() if op != "equal")
        res.append(dict(name=name, tokens=n, tok_s=speed, wrong_words=wrong, text=out))
        print(f"{name:26s} {n:5d} tokens {speed:7.1f} tok/s" + ("" if wrong is None else f"  wrong words {wrong}"), flush=True)
if a.out: json.dump(res, open(a.out, "w"), ensure_ascii=False)
