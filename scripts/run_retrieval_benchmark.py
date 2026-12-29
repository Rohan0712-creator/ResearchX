
import json
from pathlib import Path

from researchx.evaluation.dataset import load_evaluation_dataset
from researchx.evaluation.evaluator import RetrievalEvaluator
from researchx.pipeline.research_pipeline import ResearchPipeline


def main():
    dataset_path = Path("data/evaluation/retrieval_benchmark.jsonl")
    output_path = Path("data/evaluation/retrieval_report.json")

    # Load ground-truth evaluation questions.
    queries = load_evaluation_dataset(dataset_path)

    # Initialize the actual ResearchX pipeline.
    pipeline = ResearchPipeline()

    # Connect the real search method to the evaluator.
    evaluator = RetrievalEvaluator(search_fn=pipeline.search)

    # Evaluate retrieval quality at K=5.
    report = evaluator.evaluate(queries, k=5)

    # Convert the evaluation report into a JSON-compatible dictionary.
    report_data = {
        "k": report.k,
        "total_queries": report.total_queries,
        "mean_precision": report.mean_precision,
        "mean_recall": report.mean_recall,
        "mrr": report.mrr,
        "mean_ndcg": report.mean_ndcg,
        "results": [
            {
                "query": result.query,
                "retrieved_chunk_ids": result.retrieved_chunk_ids,
                "precision": result.precision,
                "recall": result.recall,
                "reciprocal_rank": result.reciprocal_rank,
                "ndcg": result.ndcg,
            }
            for result in report.results
        ],
    }

    # Save the report.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report_data, indent=4),
        encoding="utf-8",
    )

    print("\n========== RESEARCHX RETRIEVAL BENCHMARK ==========")
    print(f"Evaluation questions: {report.total_queries}")
    print(f"Precision@5: {report.mean_precision:.4f}")
    print(f"Recall@5:    {report.mean_recall:.4f}")
    print(f"MRR:         {report.mrr:.4f}")
    print(f"NDCG@5:      {report.mean_ndcg:.4f}")
    print(f"\nReport saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
