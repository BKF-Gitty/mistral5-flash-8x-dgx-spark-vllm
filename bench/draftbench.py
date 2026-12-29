"""Tokens per draft round and ms per round on fixed prose: 20 English and 20 Arabic prompts, one user, one after another.

  MHOST=10.0.0.1:8895 python3 draftbench.py [--out FILE.json] [--tokens 300] [--effort low] [--langs en,ar] [--limit N]

Temperature 0. The 95% intervals resample whole prompts (rounds inside one answer are not independent). "answer only" leaves
out the reasoning text before the answer, which is terse English even for Arabic prompts. Rounds come from the server's
draft counter, so nobody else may use the server meanwhile. Request ids carry "draftbench-<lang>-<nn>": draftreport.py uses them.
"""
import argparse, json, os, random, re, sys, time, urllib.request

EN = [
    "Write an essay of about 500 words on why cities should plant more trees.",
    "Write a 500-word essay on what we lose when we stop writing letters by hand.",
    "Write a reflective essay of about 500 words on growing older.",
    "Write a formal letter of about 400 words to a landlord asking for repairs to a leaking roof before winter.",
    "Write a warm letter of about 400 words from a grandfather to a grandchild who is leaving to study abroad.",
    "Write a letter of about 400 words to a supplier who has delivered late three times, asking for a meeting.",
    "Write a cover letter of about 400 words for a project manager applying to a hospital construction programme.",
    "Explain in about 500 words, in plain prose, how a heat pump warms a house in cold weather.",
    "Explain in about 500 words, in plain prose, why the sea is salty but rivers are not.",
    "Explain in about 500 words, in plain prose, how central banks use interest rates to slow inflation.",
    "Explain in about 500 words, in plain prose, how vaccines train the immune system.",
    "Explain to a new employee, in about 500 words of plain prose, how a company closes its accounts at month end.",
    "Write a news report of about 450 words on a fictional coastal town that opened its first desalination plant.",
    "Write a news report of about 450 words on a fictional museum recovering a painting stolen forty years ago.",
    "Write a business news story of about 450 words on two fictional logistics companies agreeing to merge.",
    "Write a feature article of about 500 words on a fictional night baker and the street the bakery stands on.",
    "Draft the confidentiality section of a services agreement in about 450 words of continuous legal prose.",
    "Write a legal memo of about 500 words on when a commercial tenant may end a lease early.",
    "Explain in about 500 words of formal prose the difference between a warranty and an indemnity in a sale contract.",
    "Write the opening 500 words of a short story about a lighthouse keeper who receives an unexpected visitor.",
]
AR = [
    "اكتب مقالاً من نحو 500 كلمة عن أهمية القراءة في حياة الشباب.",
    "اكتب مقالاً من نحو 500 كلمة عن أثر التقنية في العلاقات الأسرية.",
    "اكتب مقالاً تأملياً من نحو 500 كلمة عن الصبر ومعناه في الحياة اليومية.",
    "اكتب رسالة رسمية من نحو 400 كلمة إلى مالك عقار تطلب فيها إصلاح تسرب المياه في السقف قبل الشتاء.",
    "اكتب رسالة دافئة من نحو 400 كلمة من جد إلى حفيده الذي يسافر للدراسة في الخارج.",
    "اكتب رسالة من نحو 400 كلمة إلى مورد تأخر في التسليم ثلاث مرات وتطلب فيها عقد اجتماع.",
    "اكتب خطاب تقديم من نحو 400 كلمة لمدير مشاريع يتقدم لوظيفة في برنامج إنشاء مستشفيات.",
    "اشرح في نحو 500 كلمة وبأسلوب نثري مبسط كيف تعمل محطات تحلية مياه البحر.",
    "اشرح في نحو 500 كلمة وبأسلوب نثري مبسط لماذا تتغير فصول السنة.",
    "اشرح في نحو 500 كلمة وبأسلوب نثري مبسط كيف تستخدم البنوك المركزية أسعار الفائدة للحد من التضخم.",
    "اشرح في نحو 500 كلمة وبأسلوب نثري مبسط كيف تدرب اللقاحات جهاز المناعة.",
    "اشرح لموظف جديد في نحو 500 كلمة وبأسلوب نثري كيف تقفل الشركة حساباتها في نهاية الشهر.",
    "اكتب تقريراً إخبارياً من نحو 450 كلمة عن مدينة ساحلية خيالية افتتحت أول خط قطار فيها.",
    "اكتب تقريراً إخبارياً من نحو 450 كلمة عن متحف خيالي استعاد مخطوطة نادرة سرقت قبل أربعين عاماً.",
    "اكتب خبراً اقتصادياً من نحو 450 كلمة عن اتفاق شركتين خياليتين للنقل على الاندماج.",
    "اكتب تحقيقاً صحفياً من نحو 500 كلمة عن خباز خيالي يعمل ليلاً وعن الشارع الذي يقع فيه مخبزه.",
    "صغ بند السرية في اتفاقية خدمات في نحو 450 كلمة من النثر القانوني المتصل.",
    "اكتب مذكرة قانونية من نحو 500 كلمة عن الحالات التي يجوز فيها للمستأجر التجاري إنهاء عقد الإيجار مبكراً.",
    "اشرح في نحو 500 كلمة وبأسلوب رسمي الفرق بين الضمان والتعويض في عقد البيع.",
    "اكتب أول 500 كلمة من قصة قصيرة عن حارس منارة يستقبل زائراً لم يكن يتوقعه.",
]


def drafts(base):
    text = urllib.request.urlopen(base + "/metrics", timeout=20).read().decode()
    return sum(float(x) for x in re.findall(r"^vllm:spec_decode_num_drafts_total(?:\{[^}]*\})? (\S+)", text, re.M))


def settled_drafts(base, at_least=0):
    """The counter once it shows `at_least` and has stopped moving (it can trail the stream a little)."""
    last, t0 = drafts(base), time.time()
    while time.time() - t0 < 15:
        time.sleep(0.2)
        now = drafts(base)
        if now == last and now >= at_least:
            return now
        last = now
    sys.exit("the draft counter does not settle: is somebody else using the server, or is drafting off?")


def ask(base, model, prompt, tokens, effort, rid):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "reasoning_effort": effort}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-Request-Id": rid})
    marks, text, answer_from, resp_id, done = [], [], None, "", 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            now, d = time.time(), json.loads(line[5:])
            if "error" in d:
                sys.exit(f"{rid}: {d['error']}")
            resp_id = d.get("id") or resp_id
            n = (d.get("usage") or {}).get("completion_tokens", 0)
            delta = d["choices"][0]["delta"] if d.get("choices") else {}
            if delta.get("content"):
                if answer_from is None:
                    answer_from = done  # tokens finished before the chunk that starts the answer
                text.append(delta["content"])
            if n > done:
                marks.append((n, now))
                done = n
    return {"id": rid, "resp_id": resp_id, "tokens": done, "answer_from": answer_from, "marks": marks, "text": "".join(text)}


def interval(rows, num, den, scale=1.0, reps=2000):
    """Ratio of sums with a 95% bootstrap interval over prompts."""
    rng = random.Random(0)
    ratio = lambda rs: scale * sum(r[num] for r in rs) / max(1e-9, sum(r[den] for r in rs))
    boot = sorted(ratio(rng.choices(rows, k=len(rows))) for _ in range(reps))
    return f"{ratio(rows):6.2f} [{boot[int(.025 * reps)]:.2f}, {boot[int(.975 * reps) - 1]:.2f}]"


def report(name, rows):
    if not rows:
        return
    print(f"{name:20s} {len(rows):3d} prompts {int(sum(r['rounds'] for r in rows)):6d} rounds | tokens/round "
          f"{interval(rows, 'made', 'rounds')} | ms/round {interval(rows, 'secs', 'rounds', 1000)} | tok/s "
          f"{interval(rows, 'made', 'secs')}", flush=True)


def answer_part(row):
    """The same numbers for the answer alone, from the chunk times. One chunk is one round unless chunks were merged."""
    marks = [(0, 0.0)] + row["marks"]
    start = next((i for i, (n, _) in enumerate(marks) if n >= (row["answer_from"] or 0) and i > 0), None)
    if row["answer_from"] is None or start is None or len(marks) - start < 10:
        return None
    return {"made": marks[-1][0] - marks[start][0], "secs": marks[-1][1] - marks[start][1], "rounds": len(marks) - 1 - start}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--langs", default="en,ar")
    ap.add_argument("--limit", type=int, default=20, help="prompts per language")
    a = ap.parse_args()
    base = "http://" + os.environ.get("MHOST", "10.0.0.1:8895")
    model = os.environ.get("MODEL", "mistral-5-flash")
    ask(base, model, "Write 100 words about rain.", 64, a.effort, "draftbench-warmup")
    rows, before = [], settled_drafts(base)
    for lang in a.langs.split(","):
        for i, prompt in enumerate({"en": EN, "ar": AR}[lang][: a.limit]):
            row = ask(base, model, prompt, a.tokens, a.effort, f"draftbench-{lang}-{i:02d}")
            after = settled_drafts(base, before + 0.9 * (len(row["marks"]) - 1))
            # The first token comes from the prompt pass, not from a round.
            row.update(lang=lang, rounds=after - before, made=row["tokens"] - 1, secs=row["marks"][-1][1] - row["marks"][0][1])
            before = after
            rows.append(row)
            print(f"{row['id']:20s} {row['tokens']:4d} tokens {int(row['rounds']):4d} rounds {row['made'] / row['rounds']:5.2f} tokens/round "
                  f"{1000 * row['secs'] / row['rounds']:6.2f} ms/round  answer from token {row['answer_from']}", flush=True)
    print()
    for lang in a.langs.split(","):
        mine = [r for r in rows if r["lang"] == lang]
        report(lang, mine)
        report(lang + " answer only", [p for p in map(answer_part, mine) if p])
    report("all", rows)
    merged = 1 - sum(len(r["marks"]) - 1 for r in rows) / sum(r["rounds"] for r in rows)
    print(f"chunks merged by the stream: {100 * merged:.1f}% of rounds" + ("  -> do not trust 'answer only'" if abs(merged) > .03 else ""))
    short = [r["id"] for r in rows if r["tokens"] < a.tokens]
    if short:
        print("ended before the token limit:", ", ".join(short))
    if a.out:
        json.dump({"tokens": a.tokens, "effort": a.effort, "rows": rows}, open(a.out, "w"), ensure_ascii=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
