import time
from retrieval.query_rewriter import QueryRewriter
from retrieval.context_compressor import ContextCompressor
from evaluation.grounding import GroundingCheck


class PipelineRunner:

    def run(
        self,
        chunks,
        retriever,
        reranker,
        generator,
        evaluator,
        query
    ):

        metrics = {}

        # -----------------------------
        # QUERY REWRITE
        # -----------------------------
        t0 = time.time()
        query = QueryRewriter().rewrite(query)
        metrics["query_rewrite_time"] = time.time() - t0

        # -----------------------------
        # RETRIEVAL
        # -----------------------------
        t1 = time.time()
        results = retriever.hybrid_search(query)
        metrics["retrieval_time"] = time.time() - t1

        # -----------------------------
        # RERANKING
        # -----------------------------
        t2 = time.time()
        ranked = reranker.rerank(query, results)
        metrics["rerank_time"] = time.time() - t2

        # -----------------------------
        # CONTEXT COMPRESSION
        # -----------------------------
        t3 = time.time()
        compressed = ContextCompressor().compress(ranked)
        context = "\n".join(compressed)
        metrics["compression_time"] = time.time() - t3

        # -----------------------------
        # LLM GENERATION
        # -----------------------------
        t4 = time.time()
        answer = generator.generate(context, query)
        metrics["generation_time"] = time.time() - t4

        # -----------------------------
        # GROUNDING CHECK
        # -----------------------------
        grounded = GroundingCheck().check(answer, context)

        # -----------------------------
        # EVALUATION
        # -----------------------------
        eval_metrics = evaluator.evaluate(answer, context, metrics["generation_time"])

        # -----------------------------
        # TOKEN + COST ESTIMATION
        # -----------------------------
        tokens = len(answer.split())
        cost = tokens * 0.000002

        # -----------------------------
        # FINAL METRICS
        # -----------------------------
        metrics.update(eval_metrics)
        metrics["grounded"] = grounded
        metrics["tokens"] = tokens
        metrics["estimated_cost"] = cost

        return answer, metrics