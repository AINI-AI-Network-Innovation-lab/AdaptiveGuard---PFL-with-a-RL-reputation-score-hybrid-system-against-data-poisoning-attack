from pathlib import Path
import pickle
import sys
import types

import pandas as pd
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import flwr.common.typing as flwr_common_typing
from flwr.common import parameters_to_ndarrays

# Older pickles reference Flower's legacy compat path.
compat_typing = types.ModuleType("flwr.compat.common.typing")
compat_typing.Parameters = flwr_common_typing.Parameters
sys.modules["flwr.compat.common.typing"] = compat_typing

from evaluate_defense import (
    NUM_CLIENTS,
    clone_state_dict_cpu,
    evaluate_personalized_models,
    load_unsw_dataset,
    set_seed,
    summarize_detection_metrics,
)
from src.model import build_traffic_classifier
from src.utils import create_non_iid_split, infer_benign_label


def parse_run_dir(name: str):
    if "_delayed_activation_" in name:
        return "delayed_activation", name.split("_delayed_activation_")[1], 0.05
    if "_label_flipping_" in name:
        return "label_flipping", name.split("_label_flipping_")[1], 0.1
    if "_model_scaling_" in name:
        return "model_scaling", name.split("_model_scaling_")[1], 0.1
    if "_benign_" in name:
        return "benign", name.split("_benign_")[1], 0.1
    return None


def load_shared_feature_weights(model_path: Path, input_dim: int, output_dim: int):
    with open(model_path, "rb") as handle:
        obj = pickle.load(handle)

    shared = obj.get("weights", obj) if isinstance(obj, dict) else obj
    if isinstance(shared, flwr_common_typing.Parameters):
        return parameters_to_ndarrays(shared)

    if not isinstance(shared, dict):
        return shared

    model = build_traffic_classifier(input_dim=input_dim, output_dim=output_dim)
    feature_state = model.features.state_dict()
    filtered = {k.replace("features.", ""): v for k, v in shared.items() if k.startswith("features.")}
    if not filtered:
        filtered = {k: v for k, v in shared.items() if k in feature_state}
    model.features.load_state_dict(filtered, strict=True)
    return [v.detach().cpu().numpy() for v in model.features.parameters()]


def main():
    root = PROJECT_ROOT / "defense_results" / "temp"
    set_seed(42)
    x_all, y_all, label_mapping = load_unsw_dataset(
        str(PROJECT_ROOT / "data" / "UNSW_NB15_training-set.csv"),
        feature_k=None,
    )
    benign_label = infer_benign_label(label_mapping)
    input_dim = x_all.shape[1]
    output_dim = int(y_all.max() + 1)
    base_model = build_traffic_classifier(input_dim=input_dim, output_dim=output_dim)
    initial_classifier_state = clone_state_dict_cpu(base_model.classifier.state_dict())

    rows = []
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith("42_"):
            continue
        parsed = parse_run_dir(run_dir.name)
        if parsed is None:
            continue
        scenario, method, split_alpha = parsed
        print(f"Evaluating {run_dir.name}...")
        dataset_splits = create_non_iid_split(
            x_all,
            y_all,
            num_clients=NUM_CLIENTS,
            imbalance_alpha=split_alpha,
            train_ratio=0.85,
            seed=42,
        )
        shared_weights = load_shared_feature_weights(
            run_dir / "models" / "model_round_50.pkl",
            input_dim=input_dim,
            output_dim=output_dim,
        )
        y_true, y_pred, missing_heads = evaluate_personalized_models(
            dataset_splits=dataset_splits,
            input_dim=input_dim,
            output_dim=output_dim,
            shared_feature_weights=shared_weights,
            local_classifier_states={},
            initial_classifier_state=initial_classifier_state,
            local_head_dir=str(run_dir / "local_heads"),
        )
        attack_idx = y_true != benign_label
        benign_idx = y_true == benign_label
        detection_rate, fpr = summarize_detection_metrics(str(run_dir))
        if fpr == 0.0 and benign_idx.sum() > 0 and method in {"FedAvg", "Krum", "Multi-Krum"}:
            fpr = float((y_pred[benign_idx] != benign_label).mean())
        rows.append(
            {
                "scenario": scenario,
                "method": method,
                "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
                "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
                "asr": float((y_pred[attack_idx] == benign_label).mean()) if attack_idx.sum() > 0 else 0.0,
                "detection_rate": detection_rate,
                "fpr": fpr,
                "missing_heads": len(missing_heads),
            }
        )

    df = pd.DataFrame(rows).sort_values(["scenario", "method"])
    output_path = PROJECT_ROOT / ".trae" / "final_benchmark_summary_from_temp.csv"
    df.to_csv(output_path, index=False)
    print()
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print("Average macro_f1 by method:")
    print(df.groupby("method")["macro_f1"].mean().sort_values(ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))
    print()
    print(f"Saved summary to {output_path}")


if __name__ == "__main__":
    main()
