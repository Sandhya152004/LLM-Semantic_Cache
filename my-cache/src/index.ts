const MODEL = "@cf/baai/bge-small-en-v1.5";
const HIGH = 0.88;


const WORD_NUMS: Record<string, string> = {
	first: "1", "1st": "1", second: "2", "2nd": "2", third: "3", "3rd": "3",
	fourth: "4", "4th": "4", fifth: "5", "5th": "5",
	two: "2", three: "3", four: "4", five: "5",
};
const CONTRAST = ["exothermic", "endothermic",
	"increase", "increases", "increasing",
	"decrease", "decreases", "decreasing",
	"acidic", "basic", "positive", "negative", "not", "without"];

const OPERATIONS = [
	"area",
	"perimeter",
	"volume",
	"surface area",
	"circumference",
	"average",
	"median",
	"probability",
	"solve",
	"simplify",
	"factor",
	"derivative",
	"integral",
];

const operationSig = (q: string) => {
	const found = OPERATIONS.filter((op) => {
		const re = new RegExp(`\\b${op.replace(/ /g, "\\s+")}\\b`);
		return re.test(q);
	});

	if (found.includes("surface area")) {
		return [...new Set(found.filter((op) => op !== "area"))]
			.sort()
			.join("|");
	}

	return [...new Set(found)].sort().join("|");
};

const normalize = (q: string) => {
	return q
		.toLowerCase()
		.replace(/['’]/g, "")
		.replace(/\bx\s+squared\b/g, "x ^ 2")
		.replace(/\bx\s+cubed\b/g, "x ^ 3")
		.replace(/\bsquared\b/g, "^ 2")
		.replace(/\bcubed\b/g, "^ 3")
		.replace(/\bone[-\s]?half\b/g, "0.5")
		.replace(/\bhalf\b/g, "0.5")
		.replace(/\bwat\b/g, "what")
		.replace(/\bfotosynthesis\b/g, "photosynthesis")
		.replace(/\s+/g, " ")
		.trim();
};

const numbersSig = (q: string) => {
	const words = q.split(/[^a-z0-9.+=]+/);
	const nums = [
		...(q.match(/\d+(?:\.\d+)?/g) ?? []),
		...words.map((w) => WORD_NUMS[w]).filter(Boolean),
	];
	const flags = CONTRAST.filter((c) => words.includes(c));
	return [...new Set(nums)].sort().join("|") + "#" + flags.sort().join("|");
};

async function embed(
	env: any,
	ctx: any,
	text: string
): Promise<number[]> {
	bumpOp(env, ctx, "embedding_calls");

	const res = await env.AI.run(MODEL, {
		text: [text],
	});

	return res.data[0];
}

function cosine(a: number[], b: number[]): number {
	let dot = 0, na = 0, nb = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i] * b[i];
		na += a[i] * a[i];
		nb += b[i] * b[i];
	}
	return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// @cf/meta/llama-3.1-8b-instruct-fp8 was deprecated on 2026-11-20.
// Gemma 4 (thinking off) measured ~3.7 s per answer vs ~12 s for Llama 4 Scout.
const LLM_MODEL = "@cf/google/gemma-4-26b-a4b-it";

// Workers AI pricing for LLM_MODEL (USD per million tokens).
const LLM_INPUT_COST_PER_MILLION = 0.10;
const LLM_OUTPUT_COST_PER_MILLION = 0.30;

const STATS_KEY = "stats-clean1";

const OP_STATS_KEY = "opstats-clean1";

const OP_COST = {
	kv_read_per_million: 0.50,
	kv_write_per_million: 5.00,
	vectorize_dimension_per_million: 0.01,
	embedding_token_per_million: 0.020,
};

async function bump(
	env: any,
	ctx: any,
	path: string,
	ms: number
) {
	ctx.waitUntil(
		(async () => {
			const raw = await env.CACHE.get(STATS_KEY);
			const s = raw ? JSON.parse(raw) : {};

			const cur =
				s[path] ?? {
					count: 0,
					total_ms: 0
				};

			cur.count += 1;
			cur.total_ms += ms;

			s[path] = cur;

			await env.CACHE.put(
				STATS_KEY,
				JSON.stringify(s)
			);
		})()
	);
}

async function bumpOp(
	env: any,
	ctx: any,
	operation: string,
	value: number = 1
) {
	ctx.waitUntil(
		(async () => {
			const raw = await env.CACHE.get(OP_STATS_KEY);
			const s = raw ? JSON.parse(raw) : {};

			s[operation] = (s[operation] ?? 0) + value;

			await env.CACHE.put(
				OP_STATS_KEY,
				JSON.stringify(s)
			);
		})()
	);
}

async function readStats(env: any) {
	// Read request-level statistics
	const raw = await env.CACHE.get(STATS_KEY);
	const s = raw ? JSON.parse(raw) : {};

	// Read operation-level statistics
	const opRaw = await env.CACHE.get(OP_STATS_KEY);
	const op = opRaw ? JSON.parse(opRaw) : {};

	const kvReads = op.kv_reads ?? 0;
	const kvWrites = op.kv_writes ?? 0;
	const embeddingCalls = op.embedding_calls ?? 0;
	const vectorizeQueries = op.vectorize_queries ?? 0;
	const vectorizeDimensions =
		op.vectorize_queried_dimensions ?? 0;

	// Cache infrastructure cost estimates
	const estimatedKVReadCost =
		(kvReads / 1_000_000) *
		OP_COST.kv_read_per_million;

	const estimatedKVWriteCost =
		(kvWrites / 1_000_000) *
		OP_COST.kv_write_per_million;

	const estimatedVectorizeCost =
		(vectorizeDimensions / 1_000_000) *
		OP_COST.vectorize_dimension_per_million;

	const estimatedCacheInfrastructureCost =
		estimatedKVReadCost +
		estimatedKVWriteCost +
		estimatedVectorizeCost;

	// Request-level statistics
	const get = (k: string) =>
		s[k] ?? { count: 0, total_ms: 0 };

	const exact = get("exact-hit");
	const semantic = get("semantic-hit");
	const miss = get("miss");

	const total =
		exact.count +
		semantic.count +
		miss.count;

	const cacheHits =
		exact.count +
		semantic.count;

	const avg = (v: any) =>
		v.count
			? Math.round(v.total_ms / v.count)
			: null;

	/*
	 * Estimated LLM pricing used by this project.
	 */
	const INPUT_COST_PER_MILLION = LLM_INPUT_COST_PER_MILLION;
	const OUTPUT_COST_PER_MILLION = LLM_OUTPUT_COST_PER_MILLION;

	/*
	 * Measured baseline LLM request.
	 * These token counts were measured on the previous model
	 * (@cf/meta/llama-3.1-8b-instruct-fp8) and have not been
	 * re-measured on the current LLM_MODEL.
	 */
	const baselinePromptTokens = 50;
	const baselineCompletionTokens = 223;

	const baselineLLMCost =
		(baselinePromptTokens / 1_000_000) *
		INPUT_COST_PER_MILLION +
		(baselineCompletionTokens / 1_000_000) *
		OUTPUT_COST_PER_MILLION;

	const llmCallsAvoided = cacheHits;

	const estimatedLLMCostAvoided =
		llmCallsAvoided * baselineLLMCost;

/*
 * Exact-cache cost reduction.
 */
	const estimatedExactCacheCost =
		exact.count *
		(OP_COST.kv_read_per_million / 1_000_000);

	const exactReductionFactor =
		exact.count > 0
			? baselineLLMCost /
			(estimatedExactCacheCost / exact.count)
			: null;

	const estimatedNetSavings =
		estimatedLLMCostAvoided -
		estimatedCacheInfrastructureCost;

	return {
		total_requests: total,

		exact_hits: exact.count,
		semantic_hits: semantic.count,
		misses: miss.count,

		llm_calls_avoided: llmCallsAvoided,

		cache_hit_rate:
			total
				? +(cacheHits / total).toFixed(3)
				: null,

		avg_latency_ms: {
			exact_hit: avg(exact),
			semantic_hit: avg(semantic),
			miss: avg(miss),
		},

		operations: {
			kv_reads: kvReads,
			kv_writes: kvWrites,
			embedding_calls: embeddingCalls,
			vectorize_queries: vectorizeQueries,
			vectorize_queried_dimensions:
				vectorizeDimensions,
		},

		baseline: {
			prompt_tokens: baselinePromptTokens,
			completion_tokens: baselineCompletionTokens,
			estimated_llm_cost_usd:
				+baselineLLMCost.toFixed(9),
		},

		estimated_savings: {
			llm_cost_avoided_usd:
				+estimatedLLMCostAvoided.toFixed(9),

			cache_infrastructure_cost_usd:
				+estimatedCacheInfrastructureCost.toFixed(9),

			estimated_net_savings_usd:
				+estimatedNetSavings.toFixed(9),

			exact_hit_cost_reduction_factor:
				exactReductionFactor
					? +exactReductionFactor.toFixed(1)
					: null,
		},
	};
}

async function realLLM(
	env: any,
	q: string,
	subject: string
): Promise<{ answer: string; usage: any }> {
	const messages = [
		{
			role: "system",
			content:
				"You are a patient tutor. Answer the student's " +
				subject +
				" doubt clearly and correctly in under 150 words. Show steps for calculations.",
		},
		{
			role: "user",
			content: q,
		},
	];

	const res = await env.AI.run(LLM_MODEL, {
		messages,
		max_tokens: 400,
		temperature: 0.2,
		// Gemma 4 reasons before answering by default; with thinking on, the whole
		// token budget went to hidden reasoning and the answer came back empty.
		chat_template_kwargs: { enable_thinking: false },
	});

	return {
		answer: res.choices?.[0]?.message?.content ?? "",
		usage: res.usage
			? {
					prompt_tokens: res.usage.prompt_tokens ?? 0,
					completion_tokens: res.usage.completion_tokens ?? 0,
					total_tokens: res.usage.total_tokens ?? 0,
				}
			: null,
	};
}

const corsHeaders = {
	"Access-Control-Allow-Origin": "*",
	"Access-Control-Allow-Methods": "POST, GET, OPTIONS",
	"Access-Control-Allow-Headers": "Content-Type",
};
const json = (data: any, init: ResponseInit = {}) =>
	Response.json(data, {
		...init,
		headers: {
			...corsHeaders,
			...(init.headers || {}),
		},
	});

const DEFAULT_SUBJECT = "general";

type ParsedBody = {
	question: string;
	subject: string;
	compare_to?: string;
	debug?: boolean;
};

class BadRequestError extends Error {}

async function parseBody(request: Request): Promise<ParsedBody> {
	let raw: unknown;
	try {
		raw = await request.json();
	} catch {
		throw new BadRequestError("Request body must be valid JSON");
	}

	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new BadRequestError("Request body must be a JSON object");
	}

	const b = raw as Record<string, unknown>;

	if (typeof b.question !== "string" || !b.question.trim()) {
		throw new BadRequestError("'question' is required and must be a non-empty string");
	}

	const subject =
		typeof b.subject === "string" && b.subject.trim()
			? b.subject.trim()
			: DEFAULT_SUBJECT;

	return {
		question: b.question,
		subject,
		compare_to:
			typeof b.compare_to === "string" && b.compare_to.trim()
				? b.compare_to
				: undefined,
		debug: b.debug === true,
	};
}

export default {
	async fetch(request: Request, env: any, ctx: any): Promise<Response> {
		if (request.method === "OPTIONS") {
			return new Response(null, {
				headers: corsHeaders,
			});
		}
		try {
			return await handleRequest(request, env, ctx);
		} catch (err) {
			if (err instanceof BadRequestError) {
				return json({ error: err.message }, { status: 400 });
			}
			console.error("Unhandled worker error:", err);
			const message = err instanceof Error ? err.message : String(err);
			return json({ error: message || "Internal error" }, { status: 500 });
		}
	},
};

async function handleRequest(request: Request, env: any, ctx: any): Promise<Response> {
		const url = new URL(request.url);
		if (request.method === "GET" && url.pathname === "/stats") {
			return json(await readStats(env));
		}
		const start = Date.now();

		const body = await parseBody(request);

		const q = normalize(body.question);
		const sig = numbersSig(q);

		if (body.compare_to) {
			const other = normalize(body.compare_to);

			const [v1, v2] = await Promise.all([
				embed(env, ctx, q),
				embed(env, ctx, other),
			]);

			const similarity = cosine(v1, v2);

			const loose = await env.VECTORIZE.query(v1, {
				topK: 3,
				returnMetadata: "all",
				filter: {
					subject: body.subject,
				},
			});

			const filtered = await env.VECTORIZE.query(v1, {
				topK: 3,
				returnMetadata: "all",
				filter: {
					subject: body.subject,
					numbers_sig: sig,
					operation_sig: operationSig(q),
				},
			});

			return json({
				normalized: q,
				numbers_sig: sig,
				operation_sig: operationSig(q),
				compare_to: other,
				compare_numbers_sig: numbersSig(other),
				compare_operation_sig: operationSig(other),
				similarity,

				loose_matches: loose.matches.map((m: any) => ({
					id: m.id,
					score: m.score,
					metadata: m.metadata,
				})),

				filtered_matches: filtered.matches.map((m: any) => ({
					id: m.id,
					score: m.score,
					metadata: m.metadata,
				})),
			});
		}

		const comparisonSig = (q: string) => {
			const text = normalize(q);

			let match =
				text.match(/\bdifference between (.+?) and (.+?)(?:\?|$)/) ??
				text.match(/\bcompare (.+?) and (.+?)(?:\?|$)/) ??
				text.match(/\b(.+?)\s+(?:vs|versus)\s+(.+?)(?:\?|$)/);

			if (!match) return "";

			const clean = (s: string) =>
				s
					.replace(/^(the|a|an)\s+/g, "")
					.trim()
					.replace(/[^\w\s]/g, "")
					.replace(/\s+/g, " ");

			const a = clean(match[1]);
			const b = clean(match[2]);

			if (!a || !b) return "";

			return [a, b].sort().join("||");
		};

		const comparisonGuard = (query: string, candidate: string) => {
			const querySig = comparisonSig(query);

			// Query is not a comparison question.
			if (!querySig) return true;

			const candidateSig = comparisonSig(candidate);

			// Query is a comparison question but cached question isn't.
			if (!candidateSig) return false;

			return querySig === candidateSig;
		};

		const exactKey = "ex:" + body.subject + ":" + q;
		bumpOp(env, ctx, "kv_reads");
		const exact = await env.CACHE.get(exactKey);
		if (exact) {
			bump(env, ctx, "exact-hit", Date.now() - start);
			return json({
				answer: exact,
				path: "exact-hit",
				latency_ms: Date.now() - start,
			});
		}

		const vec = await embed(env, ctx, q);
		bumpOp(env, ctx, "vectorize_queries");
		bumpOp(env, ctx, "vectorize_queried_dimensions", 384);
		const res = await env.VECTORIZE.query(vec, {
			topK: 3,
			returnMetadata: "all",
			filter: {
				subject: body.subject,
				numbers_sig: sig,
				operation_sig: operationSig(q),
			},
		});

		const top = res.matches?.[0];

		const eligible = res.matches?.find(
			(m: any) =>
				m.score >= HIGH &&
				comparisonGuard(q, m.metadata.text)
		);

		if (eligible) {
			const ans = await env.CACHE.get(
				"ans:" + eligible.metadata.answer_id
			);

			if (ans) {
				bumpOp(env, ctx, "kv_writes");

				ctx.waitUntil(
					env.CACHE.put(
						exactKey,
						ans,
						{ expirationTtl: 60 * 60 * 24 * 90 }
					).catch((err: unknown) => console.error("Background cache write failed:", err))
				);

				bump(
					env,
					ctx,
					"semantic-hit",
					Date.now() - start
				);

				return json({
					answer: ans,
					path: "semantic-hit",
					score: eligible.score,
					matched: eligible.metadata.text,
					latency_ms: Date.now() - start,
				});
			}
		}
		let blocked: any = null;
		if (body.debug) {
			const loose = await env.VECTORIZE.query(vec, {
				topK: 1,
				returnMetadata: "all",
				filter: { subject: body.subject },
			});
			const l = loose.matches?.[0];
			if (l) blocked = { score: l.score, matched: l.metadata.text, its_sig: l.metadata.numbers_sig };
		}
		const llm = await realLLM(env, body.question, body.subject);
		const answer = llm.answer;

		if (!answer || answer.length < 5) {
			return json({ error: "LLM failed" }, { status: 502 });
		}
		const promptTokens = llm.usage?.prompt_tokens ?? 0;
		const completionTokens = llm.usage?.completion_tokens ?? 0;

		const llmCostUsd =
			(promptTokens / 1_000_000) * LLM_INPUT_COST_PER_MILLION +
			(completionTokens / 1_000_000) * LLM_OUTPUT_COST_PER_MILLION;

		const id = crypto.randomUUID();
		bumpOp(env, ctx, "kv_writes");
		bumpOp(env, ctx, "kv_writes");
		// Write the cache entries after the response is sent. The ans: entry is
		// written before the vector so a semantic match can always find its answer.
		ctx.waitUntil(
			(async () => {
				await env.CACHE.put("ans:" + id, answer, { expirationTtl: 60 * 60 * 24 * 90 });
				await env.CACHE.put(exactKey, answer, { expirationTtl: 60 * 60 * 24 * 90 });
				await env.VECTORIZE.upsert([
					{
						id,
						values: vec,
						metadata: {
							answer_id: id,
							subject: body.subject,
							numbers_sig: sig,
							operation_sig: operationSig(q),
							text: q,
						},
					},
				]);
			})().catch((err) => console.error("Background cache write failed:", err))
		);

		bump(env, ctx, "miss", Date.now() - start);

		return json({
			answer,
			path: "miss",
			top_score_seen: top ? top.score : null,
			guard_blocked: blocked,
			latency_ms: Date.now() - start,

			llm_usage: {
				prompt_tokens: promptTokens,
				completion_tokens: completionTokens,
				total_tokens: llm.usage?.total_tokens ?? 0,
			},

			estimated_llm_cost_usd: llmCostUsd,
		});
}