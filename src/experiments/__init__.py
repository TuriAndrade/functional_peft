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
from .eval_cross_model_compression import (
    build_cross_compression_runs,
    evaluate_cross_compression_runs,
)
from .eval_joint_pair_model_compression import (
    build_joint_pair_compression_runs,
    evaluate_joint_pair_compression_runs,
)

from .eval_joint_group_model_compression import (
    build_joint_group_compression_runs,
)


experiments = {
    "build_tuning_runs": build_tuning_runs,
    "build_eval_runs": build_eval_runs,
    "aggregate_eval_results": aggregate_eval_results,
    "prune_finished_runs": prune_finished_runs,
    "build_single_compression_runs": build_single_compression_runs,
    "evaluate_single_compression_runs": evaluate_single_compression_runs,
    "build_cross_compression_runs": build_cross_compression_runs,
    "evaluate_cross_compression_runs": evaluate_cross_compression_runs,
    "build_joint_pair_compression_runs": build_joint_pair_compression_runs,
    "evaluate_joint_pair_compression_runs": evaluate_joint_pair_compression_runs,
    "build_joint_group_compression_runs": build_joint_group_compression_runs,
}
