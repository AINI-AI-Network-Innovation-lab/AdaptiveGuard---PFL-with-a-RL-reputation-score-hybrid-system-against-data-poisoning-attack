# Replacement Checklist

## Generated Outputs
- Table 5.2 draft: [table_5_2_f1_comparison_seed42.csv](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/tables/table_5_2_f1_comparison_seed42.csv)
- Table 5.3 draft: [table_5_3_asr_detection_seed42.csv](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/tables/table_5_3_asr_detection_seed42.csv)
- Figure draft: [f1_evolution_exp1_benign_defense.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/f1_evolution_exp1_benign_defense.png)
- Figure draft: [f1_evolution_exp2_label_flipping.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/f1_evolution_exp2_label_flipping.png)
- Figure draft: [f1_evolution_exp3_model_scaling.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/f1_evolution_exp3_model_scaling.png)
- Figure draft: [f1_evolution_exp4_delayed_attack.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/f1_evolution_exp4_delayed_attack.png)
- Figure draft: [figure_5_1_macro_f1_no_attack.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/figure_5_1_macro_f1_no_attack.png)
- Figure draft: [figure_5_2_macro_f1_label_flipping.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/figure_5_2_macro_f1_label_flipping.png)
- Figure draft: [figure_5_3_macro_f1_model_scaling.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/figure_5_3_macro_f1_model_scaling.png)
- Figure draft: [figure_5_4_macro_f1_delayed_activation.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/figure_5_4_macro_f1_delayed_activation.png)
- Figure draft: [figure_5_5_asr_comparison.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/figure_5_5_asr_comparison.png)
- Figure draft: [figure_5_7_overall_macro_f1.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/figure_5_7_overall_macro_f1.png)
- Figure draft: [convergence_analysis.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/convergence_analysis.png)
- Figure draft: [f1_evolution.png](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/figures/f1_evolution.png)

## Available Run Logs
- `benign` / `AdaptiveGuard`
- `benign` / `FedAvg`
- `benign` / `Krum`
- `benign` / `Multi-Krum`
- `benign` / `pFL-IDS`
- `delayed_activation` / `AdaptiveGuard`
- `delayed_activation` / `FedAvg`
- `delayed_activation` / `Krum`
- `delayed_activation` / `Multi-Krum`
- `delayed_activation` / `pFL-IDS`
- `label_flipping` / `AdaptiveGuard`
- `label_flipping` / `FedAvg`
- `label_flipping` / `Krum`
- `label_flipping` / `Multi-Krum`
- `label_flipping` / `pFL-IDS`
- `model_scaling` / `AdaptiveGuard`
- `model_scaling` / `FedAvg`
- `model_scaling` / `Krum`
- `model_scaling` / `Multi-Krum`
- `model_scaling` / `pFL-IDS`

## Missing Run Logs
- None

## Data Gaps To Fill
- `Weighted F1` is not present in the current `round_metrics.csv` logs, so [table_5_2_f1_comparison_seed42.csv](file:///C:/Users/dinhb/OneDrive/Desktop/New folder/personalised-federated-learning/defense_results/tables/table_5_2_f1_comparison_seed42.csv) keeps those cells empty.
- Confusion matrix and per-class figures are still missing because `defense_results/confusion_matrix_*.csv` and `defense_results/perclass_f1_comparison.csv` are not present on disk.
- Reputation-evolution can be drawn directly from the available `reputation_updates.csv` logs in the `AdaptiveGuard` runs.

## Thesis Sections To Update
- **Abstract summary claims**: Update the headline performance numbers in the abstract. [Abstract summary claims](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L78-L84)
- **Section 5.3.1**: Replace benign-scenario Macro/Weighted F1 values and method comparisons. [Section 5.3.1](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1548-L1560)
- **Section 5.3.2**: Replace Label Flipping Macro/Weighted F1 and ASR numbers. [Section 5.3.2](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1562-L1577)
- **Section 5.3.3**: Replace Model Scaling Macro/Weighted F1 and ASR numbers. [Section 5.3.3](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1579-L1594)
- **Section 5.3.4**: Replace Delayed Activation Macro/Weighted F1 and ASR numbers. [Section 5.3.4](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1595-L1613)
- **Table 5.2**: Replace the full F1 comparison table across the four scenarios. [Table 5.2](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1614-L1621)
- **Section 5.4.1**: Replace detection-rate discussion and method ranking. [Section 5.4.1](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1626-L1635)
- **Table 5.3**: Replace ASR and detection-rate values. [Table 5.3](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1643-L1649)
- **Section 5.4.2**: Replace reputation-drop timing and honest/malicious score ranges. [Section 5.4.2](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1636-L1640)
- **Section 5.4.3**: Insert confusion matrix and per-class table once those files exist. [Section 5.4.3](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1656-L1668)
- **Section 5.4.4**: Replace false-positive percentages and counts. [Section 5.4.4](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1673-L1677)
- **Section 5.5**: Only update ablation-study numbers if you actually run ablation experiments. [Section 5.5](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1683-L1715)
- **Section 5.7**: Replace the chapter summary headline numbers. [Section 5.7](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1729-L1739)
- **Chapter 6 summary**: Replace repeated final-result claims copied into the conclusion. [Chapter 6 summary](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/datn_text.txt#L1753-L1778)
