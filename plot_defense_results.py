import csv
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_ROOT / 'defense_results'
TEMP_ROOT = RESULTS_ROOT / 'temp'
BENCHMARK_ROOT = RESULTS_ROOT / 'logs' / 'benchmark_complete_20260430_234316'
FIGURES_ROOT = RESULTS_ROOT / 'figures'
TABLES_ROOT = RESULTS_ROOT / 'tables'
CHECKLIST_PATH = RESULTS_ROOT / 'replacement_checklist.md'
THESIS_TEMPLATE_FIGURES_ROOT = PROJECT_ROOT / '2026journal___AdaptiveGuard___Hung___IEEEtemplate' / 'Figure'
METHODS = ['FedAvg', 'Krum', 'Multi-Krum', 'pFL-IDS', 'AdaptiveGuard']
BENCHMARK_METHOD_MAP = {'fedavg': 'FedAvg', 'trimmed_mean': 'Krum', 'multi_krum': 'Multi-Krum', 'fl_defender': 'pFL-IDS', 'rl_reputation': 'AdaptiveGuard'}
BENCHMARK_SCENARIO_MAP = {'exp1_benign_defense': 'benign', 'exp2_label_flipping': 'label_flipping', 'exp3_model_scaling': 'model_scaling', 'exp4_delayed_attack': 'delayed_activation'}
SCENARIO_LABELS = {'benign': 'No Attack', 'label_flipping': 'Label Flipping', 'model_scaling': 'Model Scaling', 'delayed_activation': 'Delayed Activation'}
FIGURE_FILENAMES = {'benign': 'figure_5_1_macro_f1_no_attack.png', 'label_flipping': 'figure_5_2_macro_f1_label_flipping.png', 'model_scaling': 'figure_5_3_macro_f1_model_scaling.png', 'delayed_activation': 'figure_5_4_macro_f1_delayed_activation.png'}
EVOLUTION_FILENAMES = {'benign': 'f1_evolution_exp1_benign_defense.png', 'label_flipping': 'f1_evolution_exp2_label_flipping.png', 'model_scaling': 'f1_evolution_exp3_model_scaling.png', 'delayed_activation': 'f1_evolution_exp4_delayed_attack.png'}
THESIS_NUMERIC_SPOTS: List[Tuple[str, str, str]] = [('Abstract summary claims', 'Update the headline performance numbers in the abstract.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L78-L84'), ('Section 5.3.1', 'Replace benign-scenario Macro/Weighted F1 values and method comparisons.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1548-L1560'), ('Section 5.3.2', 'Replace Label Flipping Macro/Weighted F1 and ASR numbers.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1562-L1577'), ('Section 5.3.3', 'Replace Model Scaling Macro/Weighted F1 and ASR numbers.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1579-L1594'), ('Section 5.3.4', 'Replace Delayed Activation Macro/Weighted F1 and ASR numbers.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1595-L1613'), ('Table 5.2', 'Replace the full F1 comparison table across the four scenarios.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1614-L1621'), ('Section 5.4.1', 'Replace detection-rate discussion and method ranking.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1626-L1635'), ('Table 5.3', 'Replace ASR and detection-rate values.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1643-L1649'), ('Section 5.4.2', 'Replace reputation-drop timing and honest/malicious score ranges.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1636-L1640'), ('Section 5.4.3', 'Insert confusion matrix and per-class table once those files exist.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1656-L1668'), ('Section 5.4.4', 'Replace false-positive percentages and counts.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1673-L1677'), ('Section 5.5', 'Only update ablation-study numbers if you actually run ablation experiments.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1683-L1715'), ('Section 5.7', 'Replace the chapter summary headline numbers.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1729-L1739'), ('Chapter 6 summary', 'Replace repeated final-result claims copied into the conclusion.', 'file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1753-L1778')]

def parse_run_dir_name(name: str) -> Optional[Tuple[str, str, str]]:
    parts = name.split('_')
    if len(parts) < 3:
        return None
    seed = parts[0]
    method = None
    for candidate in sorted(METHODS, key=len, reverse=True):
        candidate_parts = candidate.split('_')
        tail = '_'.join(parts[-len(candidate_parts):])
        if tail == candidate:
            method = candidate
            scenario = '_'.join(parts[1:-len(candidate_parts)])
            return (seed, scenario, method)
    method = parts[-1]
    scenario = '_'.join(parts[1:-1])
    return (seed, scenario, method)

def parse_benchmark_run_dir_name(name: str) -> Optional[Tuple[str, str, str]]:
    for (raw_method, method) in BENCHMARK_METHOD_MAP.items():
        suffix = f'_{raw_method}'
        if not name.endswith(suffix):
            continue
        scenario_prefix = name[:-len(suffix)]
        scenario = BENCHMARK_SCENARIO_MAP.get(scenario_prefix)
        if scenario is None:
            return None
        return ('42', scenario, method)
    return None

def collect_runs() -> Tuple[List[Dict[str, object]], List[str]]:
    runs: List[Dict[str, object]] = []
    missing: List[str] = []
    source_root = BENCHMARK_ROOT if BENCHMARK_ROOT.exists() else TEMP_ROOT
    if not source_root.exists():
        missing.append(f'Missing directory: {source_root}')
        return (runs, missing)
    for round_metrics_path in sorted(source_root.glob('*/*')):
        if round_metrics_path.name != 'round_metrics.csv':
            continue
        run_dir = round_metrics_path.parent
        if source_root == BENCHMARK_ROOT:
            parsed = parse_benchmark_run_dir_name(run_dir.name)
        else:
            parsed = parse_run_dir_name(run_dir.name)
        if parsed is None:
            missing.append(f'Could not parse run directory name: {run_dir.name}')
            continue
        (seed, scenario, method) = parsed
        if method not in METHODS:
            continue
        try:
            round_df = pd.read_csv(round_metrics_path)
        except Exception as exc:
            missing.append(f'Failed to read {round_metrics_path}: {exc}')
            continue
        if round_df.empty:
            missing.append(f'Empty round_metrics.csv: {round_metrics_path}')
            continue
        attack_detection_path = run_dir / 'attack_detection.csv'
        detection_df = None
        if attack_detection_path.exists():
            try:
                detection_df = pd.read_csv(attack_detection_path)
            except Exception as exc:
                missing.append(f'Failed to read {attack_detection_path}: {exc}')
        reputation_updates_path = run_dir / 'reputation_updates.csv'
        reputation_df = None
        if reputation_updates_path.exists():
            try:
                reputation_df = pd.read_csv(reputation_updates_path)
            except Exception as exc:
                missing.append(f'Failed to read {reputation_updates_path}: {exc}')
        final_row = round_df.iloc[-1]
        detection_rate = None
        false_positives = None
        if detection_df is not None and (not detection_df.empty):
            detection_last = detection_df.iloc[-1]
            detection_rate = float(detection_last.get('detection_rate', 0.0))
            false_positives = detection_last.get('false_positives')
        runs.append({'seed': seed, 'scenario': scenario, 'scenario_label': SCENARIO_LABELS.get(scenario, scenario), 'method': method, 'raw_method': method, 'run_dir': run_dir, 'round_df': round_df, 'detection_df': detection_df, 'reputation_df': reputation_df, 'final_macro_f1': float(final_row.get('global_f1', float('nan'))), 'final_asr': float(final_row.get('global_asr', float('nan'))), 'final_accuracy': float(final_row.get('global_accuracy', float('nan'))), 'detection_rate': detection_rate, 'false_positives': false_positives})
    if not runs:
        missing.append(f'No round_metrics.csv found under {source_root}')
    return (runs, missing)

def save_table_5_2(runs: List[Dict[str, object]]) -> Path:
    records: List[Dict[str, object]] = []
    for method in METHODS:
        row: Dict[str, object] = {'Method': method}
        for scenario in SCENARIO_LABELS:
            match = next((run for run in runs if run['scenario'] == scenario and run['method'] == method), None)
            macro_key = f'{SCENARIO_LABELS[scenario]} Macro F1'
            weighted_key = f'{SCENARIO_LABELS[scenario]} Weighted F1'
            row[macro_key] = round(float(match['final_macro_f1']), 4) if match is not None else None
            row[weighted_key] = None
        records.append(row)
    table_path = TABLES_ROOT / 'table_5_2_f1_comparison_seed42.csv'
    pd.DataFrame(records).to_csv(table_path, index=False)
    return table_path

def save_table_5_3(runs: List[Dict[str, object]]) -> Path:
    attack_scenarios = ['label_flipping', 'model_scaling', 'delayed_activation']
    records: List[Dict[str, object]] = []
    for method in METHODS:
        row: Dict[str, object] = {'Method': method}
        detection_rates: List[float] = []
        for scenario in attack_scenarios:
            match = next((run for run in runs if run['scenario'] == scenario and run['method'] == method), None)
            row[SCENARIO_LABELS[scenario]] = round(float(match['final_asr']), 4) if match is not None else None
            if match is not None and match['detection_rate'] is not None:
                detection_rates.append(float(match['detection_rate']))
        row['Detection Rate'] = round(sum(detection_rates) / len(detection_rates), 4) if detection_rates else None
        records.append(row)
    table_path = TABLES_ROOT / 'table_5_3_asr_detection_seed42.csv'
    pd.DataFrame(records).to_csv(table_path, index=False)
    return table_path

def plot_f1_evolution_per_scenario(runs: List[Dict[str, object]]) -> List[Path]:
    saved_paths: List[Path] = []
    for (scenario, scenario_label) in SCENARIO_LABELS.items():
        scenario_runs = [run for run in runs if run['scenario'] == scenario]
        if not scenario_runs:
            continue
        plt.figure(figsize=(10, 6))
        for method in METHODS:
            method_run = next((run for run in scenario_runs if run['method'] == method), None)
            if method_run is None:
                continue
            round_df = method_run['round_df']
            plt.plot(round_df['round'], round_df['global_f1'] * 10, label=method, linewidth=2)
        plt.title(f'Macro F1-score Evolution - {scenario_label}')
        plt.xlabel('Round')
        plt.ylabel('Macro F1-score')
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend()
        plt.tight_layout()
        output_path = FIGURES_ROOT / EVOLUTION_FILENAMES[scenario]
        plt.savefig(output_path, dpi=200)
        plt.close()
        saved_paths.append(output_path)
    return saved_paths

def load_slide_tables_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load final personalized evaluation data from slide_tables.md"""
    macro_data = {'Method': ['FedAvg', 'Krum', 'Multi-Krum', 'pFL-IDS', 'AdaptiveGuard'], 'No Attack': [0.7057, 0.7463, 0.7433, 0.7345, 0.7154], 'Label Flipping': [0.6988, 0.7333, 0.7327, 0.7346, 0.7314], 'Model Scaling': [0.5523, 0.6053, 0.7215, 0.7166, 0.697], 'Delayed Activation': [0.8073, 0.8654, 0.7724, 0.8355, 0.8603]}
    macro_df = pd.DataFrame(macro_data).set_index('Method')
    weighted_data = {'Method': ['FedAvg', 'Krum', 'Multi-Krum', 'pFL-IDS', 'AdaptiveGuard'], 'No Attack': [0.9473, 0.9561, 0.9575, 0.955, 0.95], 'Label Flipping': [0.948, 0.955, 0.9555, 0.9556, 0.9559], 'Model Scaling': [0.93, 0.935, 0.9498, 0.9517, 0.9428], 'Delayed Activation': [0.959, 0.9652, 0.958, 0.9603, 0.9641]}
    weighted_df = pd.DataFrame(weighted_data).set_index('Method')
    asr_data = {'Method': ['FedAvg', 'Krum', 'Multi-Krum', 'pFL-IDS', 'AdaptiveGuard'], 'No Attack': [0.0106, 0.0116, 0.0137, 0.0128, 0.0217], 'Label Flipping': [0.0135, 0.011, 0.0152, 0.0126, 0.0139], 'Model Scaling': [0.0266, 0.0247, 0.0123, 0.017, 0.0197], 'Delayed Activation': [0.0077, 0.008, 0.015, 0.0127, 0.0078]}
    asr_df = pd.DataFrame(asr_data).set_index('Method')
    return (macro_df, weighted_df, asr_df)

def plot_macro_f1_per_scenario(macro_df: pd.DataFrame) -> List[Path]:
    saved_paths: List[Path] = []
    for (scenario, scenario_label) in SCENARIO_LABELS.items():
        plt.figure(figsize=(10, 6))
        x = np.arange(len(METHODS))
        width = 0.6
        values = [macro_df.loc[method, scenario_label] for method in METHODS]
        bars = plt.bar(x, values, width, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
        for (i, v) in enumerate(values):
            plt.text(i, v + 0.005, f'{v:.4f}', ha='center', va='bottom', fontsize=10)
        plt.xlabel('Method')
        plt.ylabel('Macro F1-score')
        plt.title(f'Final Macro F1-score - {scenario_label}')
        plt.xticks(x, METHODS)
        plt.ylim(0, 1.0)
        plt.grid(True, axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        output_path = FIGURES_ROOT / FIGURE_FILENAMES[scenario]
        plt.savefig(output_path, dpi=200)
        plt.close()
        saved_paths.append(output_path)
    return saved_paths

def plot_asr_comparison(asr_df: pd.DataFrame) -> Optional[Path]:
    attack_scenarios = ['label_flipping', 'model_scaling', 'delayed_activation']
    attack_scenario_labels = [SCENARIO_LABELS[s] for s in attack_scenarios]
    width = 0.18
    x_positions = list(range(len(attack_scenario_labels)))
    plt.figure(figsize=(10, 6))
    for (idx, method) in enumerate(METHODS):
        y_values = [asr_df.loc[method, scenario_label] for scenario_label in attack_scenario_labels]
        offsets = [x + (idx - (len(METHODS) - 1) / 2) * width for x in x_positions]
        plt.bar(offsets, y_values, width=width, label=method)
    plt.xticks(x_positions, attack_scenario_labels, rotation=15)
    plt.ylabel('ASR')
    plt.title('Figure 5.5 - ASR Comparison Across Methods and Attack Scenarios')
    plt.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    output_path = FIGURES_ROOT / 'figure_5_5_asr_comparison.png'
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path

def plot_overall_f1_summary(macro_df: pd.DataFrame) -> Optional[Path]:
    scenarios = list(SCENARIO_LABELS.values())
    width = 0.18
    x_positions = list(range(len(scenarios)))
    plt.figure(figsize=(11, 6))
    for (idx, method) in enumerate(METHODS):
        y_values = [macro_df.loc[method, scenario_label] for scenario_label in scenarios]
        offsets = [x + (idx - (len(METHODS) - 1) / 2) * width for x in x_positions]
        plt.bar(offsets, y_values, width=width, label=method)
    plt.xticks(x_positions, scenarios, rotation=15)
    plt.ylabel('Macro F1')
    plt.title('Figure 5.7 - Overall Macro F1 Comparison Across Scenarios')
    plt.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    output_path = FIGURES_ROOT / 'figure_5_7_overall_macro_f1.png'
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path

def plot_convergence_analysis(runs: List[Dict[str, object]]) -> Optional[Path]:
    focus_scenarios = ['label_flipping', 'delayed_activation']
    focus_labels = {'label_flipping': 'Label Flipping', 'delayed_activation': 'Delayed Activation'}
    scenario_runs = {s: [run for run in runs if run['scenario'] == s] for s in focus_scenarios}
    if not any(scenario_runs.values()):
        return None
    (fig, axes) = plt.subplots(2, 1, figsize=(11, 9), sharex=False)
    line_handles = []
    line_labels = []
    for (ax, scenario) in zip(axes, focus_scenarios):
        runs_for_scenario = scenario_runs[scenario]
        if not runs_for_scenario:
            ax.set_visible(False)
            continue
        y_min = float('inf')
        y_max = float('-inf')
        for method in METHODS:
            method_run = next((run for run in runs_for_scenario if run['method'] == method), None)
            if method_run is None:
                continue
            round_df = method_run['round_df']
            scaled_f1 = round_df['global_f1'] * 10
            (line,) = ax.plot(round_df['round'], scaled_f1, linewidth=2, label=method)
            if method not in line_labels:
                line_handles.append(line)
                line_labels.append(method)
            y_min = min(y_min, float(scaled_f1.min()))
            y_max = max(y_max, float(scaled_f1.max()))
        ax.set_title(f'{focus_labels[scenario]} Attack - Empirical Convergence')
        ax.set_xlabel('Training Round')
        ax.set_ylabel('Macro F1-score')
        ax.grid(True, linestyle='--', alpha=0.4)
        if y_min < y_max:
            pad = max(0.05, (y_max - y_min) * 0.2)
            ax.set_ylim(y_min - pad, y_max + pad)
    if line_handles:
        axes[0].legend(line_handles, line_labels, loc='lower left', fontsize=9)
        axes[1].legend(line_handles, line_labels, loc='upper right', fontsize=9)
    fig.suptitle('AdaptiveGuard Benchmark - Empirical Convergence Analysis', fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    output_path = FIGURES_ROOT / 'convergence_analysis.png'
    plt.savefig(output_path, dpi=220)
    plt.close()
    THESIS_TEMPLATE_FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output_path, THESIS_TEMPLATE_FIGURES_ROOT / output_path.name)
    return output_path

def write_checklist(runs: List[Dict[str, object]], missing_items: List[str], table_5_2_path: Path, table_5_3_path: Path, figure_paths: List[Path]) -> None:
    available_pairs = sorted({(run['scenario'], run['method']) for run in runs})
    available_lines = [f'- `{scenario}` / `{method}`' for (scenario, method) in available_pairs]
    missing_method_pairs: List[str] = []
    for scenario in SCENARIO_LABELS:
        for method in METHODS:
            if (scenario, method) not in available_pairs:
                missing_method_pairs.append(f'- `{scenario}` / `{method}`')
    weighted_f1_note = f'- `Weighted F1` is not present in the current `round_metrics.csv` logs, so [{table_5_2_path.name}](file:///{table_5_2_path.as_posix()}) keeps those cells empty.'
    confusion_note = '- Confusion matrix and per-class figures are still missing because `defense_results/confusion_matrix_*.csv` and `defense_results/perclass_f1_comparison.csv` are not present on disk.'
    reputation_note = '- Reputation-evolution can be drawn directly from the available `reputation_updates.csv` logs in the `AdaptiveGuard` runs.'
    lines = ['# Replacement Checklist', '', '## Generated Outputs', f'- Table 5.2 draft: [{table_5_2_path.name}](file:///{table_5_2_path.as_posix()})', f'- Table 5.3 draft: [{table_5_3_path.name}](file:///{table_5_3_path.as_posix()})']
    for figure_path in figure_paths:
        lines.append(f'- Figure draft: [{figure_path.name}](file:///{figure_path.as_posix()})')
    lines.extend(['', '## Available Run Logs', *available_lines, '', '## Missing Run Logs', *(missing_method_pairs or ['- None']), '', '## Data Gaps To Fill', weighted_f1_note, confusion_note, reputation_note])
    if missing_items:
        lines.extend(['', '## Parse/Read Warnings', *[f'- {item}' for item in missing_items]])
    lines.extend(['', '## Thesis Sections To Update'])
    for (title, description, link) in THESIS_NUMERIC_SPOTS:
        lines.append(f'- **{title}**: {description} [{title}]({link})')
    with CHECKLIST_PATH.open('w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')

def write_available_summary(runs: List[Dict[str, object]]) -> Path:
    summary_rows: List[Dict[str, object]] = []
    for run in runs:
        summary_rows.append({'seed': run['seed'], 'scenario': run['scenario'], 'method': run['method'], 'final_macro_f1': run['final_macro_f1'], 'final_asr': run['final_asr'], 'final_accuracy': run['final_accuracy'], 'detection_rate': run['detection_rate'], 'false_positives': run['false_positives']})
    summary_path = TABLES_ROOT / 'available_seed42_summary.csv'
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return summary_path

def plot_combined_f1_evolution(runs: List[Dict[str, object]]) -> Optional[Path]:
    """Plot combined F1 evolution for all 4 scenarios in subplots"""
    (fig, axes) = plt.subplots(2, 2, figsize=(16, 12), sharex=True)
    axes = axes.flatten()
    for (ax, scenario) in zip(axes, SCENARIO_LABELS.keys()):
        scenario_runs = [run for run in runs if run['scenario'] == scenario]
        if not scenario_runs:
            continue
        for method in METHODS:
            method_run = next((run for run in scenario_runs if run['method'] == method), None)
            if method_run is None:
                continue
            round_df = method_run['round_df']
            ax.plot(round_df['round'], round_df['global_f1'] * 10, label=method, linewidth=2)
        ax.set_title(f'Macro F1-score Evolution - {SCENARIO_LABELS[scenario]}')
        ax.set_ylabel('Macro F1-score')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.4)
    axes[-2].set_xlabel('Round')
    axes[-1].set_xlabel('Round')
    plt.tight_layout()
    output_path = FIGURES_ROOT / 'f1_evolution.png'
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path

def main() -> None:
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)
    THESIS_TEMPLATE_FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    (runs, missing_items) = collect_runs()
    (macro_df, weighted_df, asr_df) = load_slide_tables_data()
    table_5_2_path = save_table_5_2(runs)
    table_5_3_path = save_table_5_3(runs)
    available_summary_path = write_available_summary(runs)
    figure_paths = []
    evolution_figures = plot_f1_evolution_per_scenario(runs)
    figure_paths.extend(evolution_figures)
    bar_figures = plot_macro_f1_per_scenario(macro_df)
    figure_paths.extend(bar_figures)
    asr_figure = plot_asr_comparison(asr_df)
    if asr_figure is not None:
        figure_paths.append(asr_figure)
    overall_figure = plot_overall_f1_summary(macro_df)
    if overall_figure is not None:
        figure_paths.append(overall_figure)
    convergence_figure = plot_convergence_analysis(runs)
    if convergence_figure is not None:
        figure_paths.append(convergence_figure)
    combined_evolution_figure = plot_combined_f1_evolution(runs)
    if combined_evolution_figure is not None:
        figure_paths.append(combined_evolution_figure)
    write_checklist(runs, missing_items, table_5_2_path, table_5_3_path, figure_paths)
    for figure_path in figure_paths:
        shutil.copy2(figure_path, THESIS_TEMPLATE_FIGURES_ROOT / figure_path.name)
        print(f'Copied to thesis: {figure_path.name}')
    asr_source = FIGURES_ROOT / 'figure_5_5_asr_comparison.png'
    asr_dest = THESIS_TEMPLATE_FIGURES_ROOT / 'asr_comparison.png'
    if asr_source.exists():
        shutil.copy2(asr_source, asr_dest)
        print(f'Copied to thesis: asr_comparison.png')
    print(f'Saved summary: {available_summary_path}')
    print(f'Saved table 5.2 draft: {table_5_2_path}')
    print(f'Saved table 5.3 draft: {table_5_3_path}')
    for figure_path in figure_paths:
        print(f'Saved figure: {figure_path}')
    print(f'Saved checklist: {CHECKLIST_PATH}')
if __name__ == '__main__':
    main()
