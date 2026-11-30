from .top_1_acc import (
    build_tuning_runs,
    build_eval_runs,
    aggregate_eval_results,
    prune_finished_runs,
)
from .eval_single_model_compression import (
    build_single_compression_runs,
    evaluate_single_compression_runs,
)

from .analyze_task_importance import build_importance_analysis_run

experiments = {
    "build_tuning_runs": build_tuning_runs,
    "build_eval_runs": build_eval_runs,
    "aggregate_eval_results": aggregate_eval_results,
    "prune_finished_runs": prune_finished_runs,
    "build_single_compression_runs": build_single_compression_runs,
    "evaluate_single_compression_runs": evaluate_single_compression_runs,
    "build_importance_analysis_run": build_importance_analysis_run,
}
