import requests
import time
import csv
import statistics
from datetime import datetime

BASE_URL = "https://my-cache.llm-cache.workers.dev"
# Fresh namespace for every benchmark run so old cache/vector entries cannot contaminate results.
RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S")
SUBJECT_PREFIX = f"cost-benchmark-{RUN_ID}"
# =========================================================
# TEST DATA
# =========================================================

# Each seed should ideally produce a fresh LLM miss.
SEED_CASES = [
    ("What is photosynthesis?", "biology"),
    ("What is an acid?", "chemistry"),
    ("What is probability?", "mathematics"),
    ("What is gravity?", "physics"),
    ("What is a prime number?", "mathematics"),
    ("What is the derivative of x squared?", "mathematics"),
    ("Why does the Moon have phases?", "astronomy"),
    ("What is an exothermic reaction?", "chemistry"),
    ("What is the perimeter of a square?", "mathematics"),
    ("What is osmosis?", "biology"),
]


# The first question is seeded above.
# The second question is the semantic/paraphrase query.
SEMANTIC_CASES = [
    (
        "What is photosynthesis?",
        "What does photosynthesis mean?",
        "biology",
    ),
    (
        "What is an acid?",
        "What exactly is an acid?",
        "chemistry",
    ),
    (
        "What is probability?",
        "What does probability mean?",
        "mathematics",
    ),
    (
        "What is gravity?",
        "Can you explain what gravity is?",
        "physics",
    ),
    (
        "What is a prime number?",
        "What do we mean by a prime number?",
        "mathematics",
    ),
    (
        "What is the derivative of x squared?",
        "How do we find the derivative of x squared?",
        "mathematics",
    ),
    (
        "Why does the Moon have phases?",
        "What causes the Moon to appear in different phases?",
        "astronomy",
    ),
    (
        "What is an exothermic reaction?",
        "What does an exothermic reaction mean?",
        "chemistry",
    ),
    (
        "What is the perimeter of a square?",
        "How do you define the perimeter of a square?",
        "mathematics",
    ),
    (
        "What is osmosis?",
        "Can you explain the process of osmosis?",
        "biology",
    ),
]


# Completely new questions.
# These should produce genuine misses.
MISS_CASES = [
    ("Explain the Doppler effect.", "physics"),
    ("What is the pH scale?", "chemistry"),
    ("Explain Bayes theorem.", "mathematics"),
    ("What is an electric field?", "physics"),
    ("What is DNA replication?", "biology"),
    ("What is an isotope?", "chemistry"),
    ("What is a matrix in mathematics?", "mathematics"),
    ("Explain conservation of momentum.", "physics"),
    ("What is machine learning?", "computer-science"),
    ("What is an ecosystem?", "biology"),
]


# =========================================================
# RESULT STORAGE
# =========================================================

results = []


# =========================================================
# REQUEST FUNCTION
# =========================================================

def ask(question, subject, label):
    start = time.perf_counter()

    benchmark_subject = f"{SUBJECT_PREFIX}-{subject}"

    payload = {
        "question": question,
        "subject": benchmark_subject,
        "debug": False,
    }

    print(f"  subject sent: {benchmark_subject}")

    response = requests.post(
        BASE_URL,
        json=payload,
        timeout=120,
    )

    latency_ms = (time.perf_counter() - start) * 1000

    response.raise_for_status()

    data = response.json()

    # Worker returns token usage under "llm_usage".
    usage = data.get("llm_usage") or {}

    row = {
        "label": label,
        "question": question,
        "subject": benchmark_subject,
        "path": data.get("path"),
        "latency_ms": round(latency_ms, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "llm_cost": data.get("estimated_llm_cost_usd"),
        "score": data.get("score"),
        "matched": data.get("matched"),
    }

    results.append(row)

    print(
        f"{label:8s} | "
        f"{str(row['path']):14s} | "
        f"{latency_ms:8.0f} ms | "
        f"{question}"
    )

    return row

# =========================================================
# LLM COST CALCULATION
# =========================================================

# Prices for @cf/meta/llama-3.1-8b-instruct-fp8 (retired); results in cost_benchmark_results.csv were measured with this model.
INPUT_PRICE_PER_MILLION = 0.152
OUTPUT_PRICE_PER_MILLION = 0.287


def calculate_llm_cost(prompt_tokens, completion_tokens):
    if prompt_tokens is None or completion_tokens is None:
        return None

    return (
        prompt_tokens / 1_000_000 * INPUT_PRICE_PER_MILLION
        +
        completion_tokens / 1_000_000 * OUTPUT_PRICE_PER_MILLION
    )


# =========================================================
# STEP 1 — SEED
# =========================================================

print()
print("=" * 70)
print("STEP 1 — SEED QUESTIONS")
print("=" * 70)

for question, subject in SEED_CASES:
    ask(question, subject, "seed")


# Give Vectorize time to make the vectors queryable.
print()
print("Waiting 60 seconds for Vectorize propagation...")
time.sleep(60)


# =========================================================
# STEP 2 — EXACT CACHE
# =========================================================

print()
print("=" * 70)
print("STEP 2 — EXACT CACHE HITS")
print("=" * 70)

for question, subject in SEED_CASES:
    ask(question, subject, "exact")


# =========================================================
# STEP 3 — SEMANTIC CACHE
# =========================================================

print()
print("=" * 70)
print("STEP 3 — SEMANTIC CACHE")
print("=" * 70)

for original, paraphrase, subject in SEMANTIC_CASES:

    row = ask(
        paraphrase,
        subject,
        "semantic",
    )

    # IMPORTANT:
    # We deliberately DO NOT retry semantic misses.
    #
    # If the result is "miss", it remains a semantic miss.
    # Retrying would cause the first miss to cache the paraphrase,
    # turning the retry into an exact hit and corrupting the
    # benchmark.


# =========================================================
# STEP 4 — GENUINE MISSES
# =========================================================

print()
print("=" * 70)
print("STEP 4 — NEW QUESTIONS / MISSES")
print("=" * 70)

for question, subject in MISS_CASES:
    ask(question, subject, "miss")


# =========================================================
# CALCULATE PATH COUNTS
# =========================================================

seed_rows = [
    r for r in results
    if r["label"] == "seed"
]

exact_rows = [
    r for r in results
    if r["label"] == "exact"
]

semantic_rows = [
    r for r in results
    if r["label"] == "semantic"
]

miss_rows = [
    r for r in results
    if r["label"] == "miss"
]


exact_hits = sum(
    r["path"] == "exact-hit"
    for r in exact_rows
)

semantic_hits = sum(
    r["path"] == "semantic-hit"
    for r in semantic_rows
)

semantic_misses = sum(
    r["path"] == "miss"
    for r in semantic_rows
)

genuine_misses = sum(
    r["path"] == "miss"
    for r in miss_rows
)


# =========================================================
# LATENCY HELPERS
# =========================================================

def latency_values(rows):
    return [
        r["latency_ms"]
        for r in rows
        if r["latency_ms"] is not None
    ]


def average(values):
    if not values:
        return None

    return statistics.mean(values)


def percentile_95(values):
    if not values:
        return None

    values = sorted(values)

    index = int(0.95 * (len(values) - 1))

    return values[index]


exact_latency = latency_values(exact_rows)
semantic_latency = latency_values(semantic_rows)
miss_latency = latency_values(miss_rows)


# =========================================================
# ACTUAL LLM COSTS
# =========================================================

# Calculate directly from token usage instead of relying
# on a particular response field.

for row in results:

    row["calculated_llm_cost"] = calculate_llm_cost(
        row["prompt_tokens"],
        row["completion_tokens"],
    )


miss_costs = [
    r["calculated_llm_cost"]
    for r in results
    if r["path"] == "miss"
    and r["calculated_llm_cost"] is not None
]


total_llm_cost = sum(miss_costs)

average_llm_cost = (
    statistics.mean(miss_costs)
    if miss_costs
    else None
)


# =========================================================
# MODELED CACHE COSTS
# =========================================================

# These are marginal list-price estimates, NOT actual
# Cloudflare invoice measurements.

KV_READ_PER_MILLION = 0.50
KV_WRITE_PER_MILLION = 5.00

EMBEDDING_PER_MILLION_TOKENS = 0.020

VECTORIZE_PER_MILLION_DIMENSIONS = 0.01

VECTOR_DIMENSIONS = 384

# Approximate question token count used for embedding.
AVG_EMBEDDING_TOKENS = 12


# Exact hit:
#
# 1 KV read
#
exact_hit_cost = (
    KV_READ_PER_MILLION / 1_000_000
)


# Semantic hit:
#
# 1 embedding
# 1 Vectorize query
# 1 KV answer read
# 1 KV exact-cache promotion write
#
semantic_hit_cost = (
    AVG_EMBEDDING_TOKENS
    / 1_000_000
    * EMBEDDING_PER_MILLION_TOKENS
    +
    VECTOR_DIMENSIONS
    / 1_000_000
    * VECTORIZE_PER_MILLION_DIMENSIONS
    +
    2 * KV_READ_PER_MILLION
    / 1_000_000
    +
    KV_WRITE_PER_MILLION
    / 1_000_000
)


# =========================================================
# COST SAVINGS
# =========================================================

if average_llm_cost:
    exact_reduction = (
        average_llm_cost
        / exact_hit_cost
    )

    semantic_reduction = (
        average_llm_cost
        / semantic_hit_cost
    )
else:
    exact_reduction = None
    semantic_reduction = None


# =========================================================
# SAVE CSV
# =========================================================

fieldnames = [
    "label",
    "question",
    "subject",
    "path",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "llm_cost",
    "calculated_llm_cost",
    "score",
    "matched",
]


with open(
    "cost_benchmark_results.csv",
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()

    for row in results:
        writer.writerow({
            key: row.get(key)
            for key in fieldnames
        })


# =========================================================
# FINAL REPORT
# =========================================================

print()
print("=" * 70)
print("FINAL COST BENCHMARK")
print("=" * 70)

print()
print("REQUEST COUNTS")

print(f"Seed requests:             {len(seed_rows)}")
print(f"Exact-cache requests:      {len(exact_rows)}")
print(f"Semantic requests:         {len(semantic_rows)}")
print(f"New-question requests:     {len(miss_rows)}")
print(f"Total HTTP requests:       {len(results)}")

print()
print("CACHE RESULTS")

print(f"Exact cache hits:          {exact_hits}/{len(exact_rows)}")

print(
    f"Semantic cache hits:       "
    f"{semantic_hits}/{len(semantic_rows)}"
)

print(
    f"Semantic misses:           "
    f"{semantic_misses}/{len(semantic_rows)}"
)

print(
    f"New-question misses:       "
    f"{genuine_misses}/{len(miss_rows)}"
)


# =========================================================
# LATENCY
# =========================================================

print()
print("LATENCY")

if exact_latency:
    print(
        f"Exact hit:      "
        f"avg={average(exact_latency):.0f} ms, "
        f"P95={percentile_95(exact_latency):.0f} ms"
    )
else:
    print("Exact hit:      no observations")


if semantic_latency:
    print(
        f"Semantic path:  "
        f"avg={average(semantic_latency):.0f} ms, "
        f"P95={percentile_95(semantic_latency):.0f} ms"
    )
else:
    print("Semantic path:  no observations")


if miss_latency:
    print(
        f"LLM miss:       "
        f"avg={average(miss_latency):.0f} ms, "
        f"P95={percentile_95(miss_latency):.0f} ms"
    )
else:
    print("LLM miss:       no observations")


# =========================================================
# COST
# =========================================================

print()
print("LLM COST")

if average_llm_cost is not None:
    print(
        f"Average LLM miss cost:    "
        f"${average_llm_cost:.8f}"
    )

    print(
        f"Total LLM cost:           "
        f"${total_llm_cost:.8f}"
    )
else:
    print("LLM cost:                  unavailable")


print()
print("MODELED CACHE COST")

print(
    f"Exact hit:                 "
    f"${exact_hit_cost:.8f}"
)

print(
    f"Semantic hit:              "
    f"${semantic_hit_cost:.8f}"
)


if exact_reduction:
    print(
        f"\nExact-hit reduction:       "
        f"{exact_reduction:.1f}x"
    )

if semantic_reduction:
    print(
        f"Semantic-hit reduction:    "
        f"{semantic_reduction:.1f}x"
    )


# =========================================================
# IMPORTANT INTERPRETATION
# =========================================================

print()
print("=" * 70)
print("INTERPRETATION")
print("=" * 70)

print(
    """
Exact-hit cost is modeled as one KV read.
Semantic-hit cost includes embedding + Vectorize +
KV operations.

These are marginal list-price estimates, not an
actual Cloudflare invoice measurement.

The benchmark CSV is the source of truth for this run.
"""
)

print()
print("Saved:")
print("  cost_benchmark_results.csv")
print("=" * 70)