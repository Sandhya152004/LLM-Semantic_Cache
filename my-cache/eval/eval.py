"""
Offline evaluation for the semantic cache.

Run (in the same folder as pairs.csv):
    pip install requests matplotlib
    python eval.py

What it does:
  1. Sends every pair in pairs.csv to YOUR deployed Worker (compare_to mode),
     which returns the similarity score, number signatures, and operation signatures.
     Scores are saved in scores.json, so re-runs are instant.
  2. Sweeps the similarity threshold and reports, with and without the guard:
       hit rate        = share of "same" pairs that would be served from cache
       false-hit rate  = share of "different" pairs that would be served (wrong answer)
  3. Prints a breakdown by pair type, lists the errors, saves eval_plot.png
     and eval_results.csv.
"""
import csv
import json
import os
import time
import re

import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = "https://my-cache.llm-cache.workers.dev"  # <-- your Worker URL
PAIRS_FILE = "pairs.csv"
SCORES_FILE = "scores.json"
FALSE_HIT_BUDGET = 0.05  # max share of "different" pairs we allow to be wrongly served
THRESHOLDS = [round(0.50 + 0.01 * i, 2) for i in range(50)]  # 0.50 ... 0.99


def load_pairs():
    with open(PAIRS_FILE, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fetch_scores(pairs):
    scores = {}
    if os.path.exists(SCORES_FILE):
        with open(SCORES_FILE, encoding="utf-8") as f:
            scores = json.load(f)
    for p in pairs:
        old = scores.get(p["id"])
        if old and old["a"] == p["a"] and old["b"] == p["b"]:
            continue
        for attempt in range(3):
            try:
                r = requests.post(
                    URL,
                    json={"question": p["a"], "subject": "eval", "compare_to": p["b"]},
                    timeout=60,
                )
                r.raise_for_status()
                d = r.json()
                scores[p["id"]] = {
                    "a": p["a"],
                    "b": p["b"],
                    "sim": d["similarity"],
                    "sig_a": d["numbers_sig"],
                    "sig_b": d["compare_numbers_sig"],
                    "op_a": d["operation_sig"],
                    "op_b": d["compare_operation_sig"],
                }
                print(f"  scored pair {p['id']}: {d['similarity']:.3f}")
                break
            except Exception as e:
                print(f"  pair {p['id']} attempt {attempt + 1} failed: {e}")
                time.sleep(3)
        with open(SCORES_FILE, "w", encoding="utf-8") as f:
            json.dump(scores, f, indent=1)
        time.sleep(0.3)
    return scores

def comparison_sig(text):
    """
    Extract the two concepts from comparison-style questions.

    Examples:
      "What is the difference between speed and velocity?"
        -> "speed||velocity"

      "Compare speed and acceleration"
        -> "acceleration||speed"

      Non-comparison question
        -> ""
    """
    text = text.lower().strip()

    patterns = [
        r"\bdifference between (.+?) and (.+?)(?:\?|$)",
        r"\bcompare (.+?) and (.+?)(?:\?|$)",
        r"\b(.+?)\s+(?:vs|versus)\s+(.+?)(?:\?|$)",
    ]

    match = None

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            break

    if not match:
        return ""

    def clean(s):
        s = s.strip()
        s = re.sub(r"^(the|a|an)\s+", "", s)
        s = re.sub(r"[^\w\s]", "", s)
        s = re.sub(r"\s+", " ", s)
        return s.strip()

    a = clean(match.group(1))
    b = clean(match.group(2))

    if not a or not b:
        return ""

    return "||".join(sorted([a, b]))


def comparison_guard(query, candidate):
    """
    Allow normal questions.

    For comparison questions, require the same two concepts
    to be compared.
    """
    query_sig = comparison_sig(query)

    # Query isn't a comparison question.
    if not query_sig:
        return True

    candidate_sig = comparison_sig(candidate)

    # Query is a comparison question but candidate isn't.
    if not candidate_sig:
        return False

    return query_sig == candidate_sig

def main():
    pairs = load_pairs()
    print(f"Loaded {len(pairs)} pairs. Scoring any that are not cached yet...")
    scores = fetch_scores(pairs)

    rows = []
    for p in pairs:
        s = scores.get(p["id"])
        if not s:
            print(f"  WARNING: no score for pair {p['id']}, skipping")
            continue
        rows.append(
            {
                "id": p["id"],
                "a": p["a"],
                "b": p["b"],
                "label": p["label"],
                "type": p["type"],
                "sim": s["sim"],
                "guard_ok": (
                    s["sig_a"] == s["sig_b"]
                    and s["op_a"] == s["op_b"]
                    and comparison_guard(p["a"], p["b"])
                ),
            }
        )

    same = [r for r in rows if r["label"] == "same"]
    diff = [r for r in rows if r["label"] == "different"]
    print(f"\n{len(same)} 'same' pairs, {len(diff)} 'different' pairs")
    print(f"With {len(diff)} different pairs, one wrong hit = {1 / len(diff):.1%} false-hit rate.")

    def is_hit(r, t, use_guard):
        return r["sim"] >= t and (r["guard_ok"] or not use_guard)

    def rates(t, use_guard):
        hr = sum(is_hit(r, t, use_guard) for r in same) / len(same)
        fr = sum(is_hit(r, t, use_guard) for r in diff) / len(diff)
        return hr, fr

    # ---- threshold table
    print("\n=== Threshold sweep (hit rate / false-hit rate) ===")
    print(f"{'thr':>5} | {'no guard':>17} | {'with guard':>17}")
    for t in [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
        h0, f0 = rates(t, False)
        h1, f1 = rates(t, True)
        print(f"{t:>5.2f} | {h0:>7.1%} / {f0:>6.1%}  | {h1:>7.1%} / {f1:>6.1%}")

    # ---- best threshold under the false-hit budget
    def choose(use_guard):
        ok = []
        for t in THRESHOLDS:
            hr, fr = rates(t, use_guard)
            if fr <= FALSE_HIT_BUDGET:
                ok.append((hr, t))
        return max(ok) if ok else None

    print(f"\n=== Best operating point with false-hit budget <= {FALSE_HIT_BUDGET:.0%} ===")
    best = {}
    for name, use_guard in [("no guard", False), ("with guard", True)]:
        c = choose(use_guard)
        best[name] = c
        if c:
            hr, t = c
            _, fr = rates(t, use_guard)
            print(f"{name:>10}: threshold {t:.2f} -> hit rate {hr:.1%}, false-hit rate {fr:.1%}")
        else:
            print(f"{name:>10}: no threshold meets the budget")

    t_star = best["with guard"][1] if best["with guard"] else 0.90

    # ---- breakdown by type at the chosen threshold
    print(f"\n=== Breakdown by pair type at threshold {t_star:.2f} ===")
    print("(for 'same' types higher is better; for 'different' types lower is better)")
    print(f"{'type':<18} {'label':<9} {'n':>3} {'served, no guard':>17} {'served, guard':>14}")
    types = []
    for r in rows:
        if (r["type"], r["label"]) not in types:
            types.append((r["type"], r["label"]))
    for ty, lab in types:
        grp = [r for r in rows if r["type"] == ty and r["label"] == lab]
        a = sum(is_hit(r, t_star, False) for r in grp) / len(grp)
        b = sum(is_hit(r, t_star, True) for r in grp) / len(grp)
        print(f"{ty:<18} {lab:<9} {len(grp):>3} {a:>17.0%} {b:>14.0%}")

    # ---- list the errors
    print(f"\n=== Wrong hits (guard on, threshold {t_star:.2f}) ===")
    wrong = [r for r in diff if is_hit(r, t_star, True)]
    if not wrong:
        print("none")
    for r in wrong:
        print(f"  [{r['type']}] {r['sim']:.3f}  '{r['a']}'  vs  '{r['b']}'")

    print(f"\n=== Missed paraphrases (guard on, threshold {t_star:.2f}) ===")
    for r in same:
        if not is_hit(r, t_star, True):
            why = "blocked by guard" if r["sim"] >= t_star else "below threshold"
            print(f"  [{r['type']}] {r['sim']:.3f} ({why})  '{r['a']}'  vs  '{r['b']}'")

    # ---- save per-pair results
    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "a", "b", "label", "type", "similarity", "guard_match"])
        for r in rows:
            w.writerow([r["id"], r["a"], r["b"], r["label"], r["type"], round(r["sim"], 4), r["guard_ok"]])

    # ---- plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    for name, use_guard, color in [("no guard", False, "tab:red"), ("with guard", True, "tab:green")]:
        pts = [rates(t, use_guard) for t in THRESHOLDS]
        ax.plot([p[1] for p in pts], [p[0] for p in pts], marker="o", ms=3, label=name, color=color)
    if best["with guard"]:
        hr, t = best["with guard"]
        _, fr = rates(t, True)
        ax.scatter([fr], [hr], s=120, facecolors="none", edgecolors="black", label=f"chosen (thr {t:.2f})")
    ax.axvline(FALSE_HIT_BUDGET, ls="--", color="gray", lw=1)
    ax.set_xlabel("False-hit rate (wrong answers served)")
    ax.set_ylabel("Hit rate (paraphrases served from cache)")
    ax.set_title("Hit rate vs false-hit rate across thresholds")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist([r["sim"] for r in same], bins=20, range=(0.2, 1.0), alpha=0.6, label="same answer", color="tab:blue")
    ax.hist([r["sim"] for r in diff], bins=20, range=(0.2, 1.0), alpha=0.6, label="different answer", color="tab:orange")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of pairs")
    ax.set_title("Similarity scores overlap")
    ax.legend()

    plt.tight_layout()
    plt.savefig("eval_plot.png", dpi=150)
    print("\nSaved eval_results.csv and eval_plot.png")


if __name__ == "__main__":
    main()
