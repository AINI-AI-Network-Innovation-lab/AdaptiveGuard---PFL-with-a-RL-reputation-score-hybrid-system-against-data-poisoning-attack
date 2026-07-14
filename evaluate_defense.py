import argparse
import numpy as np
import pandas as pd
import csv
import os
import random
import shutil
import torch
import flwr as fl
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from pathlib import Path
import logging
from typing import Dict, List, Optional, Any, Tuple
import sys
import warnings
import traceback
warnings.filterwarnings('ignore')
os.environ['RAY_DISABLE_IMPORT_WARNING'] = '1'
os.environ['RAY_LOG_TO_STDERR'] = '0'
sys.path.append('src')
from src.model import build_traffic_classifier
from src.client import SDNFlowerClient
from src.strategy import RLReputationStrategy
from src.aggregator import RLReputationAggregator
from src.utils import create_non_iid_split, infer_benign_label, load_and_preprocess_unsw_dataset
from src.simple_benchmarks import create_simple_benchmark_strategy, SimpleFedAvgStrategy, SimpleMultiKrumStrategy
from src.metrics import MetricsTracker
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
NUM_CLIENTS = 20
NUM_ATTACKERS = 6
NUM_ROUNDS = 50

def set_seed(seed: int):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_unsw_dataset(data_path: str, feature_k: Optional[int]=None):
    """Load UNSW-NB15 dataset exactly like main.py"""
    (x_all, y_all, label_mapping, feature_names) = load_and_preprocess_unsw_dataset(data_path, feature_k=feature_k, random_state=42)
    logger.info(f'Loaded UNSW-NB15: {x_all.shape[0]} samples, {x_all.shape[1]} features, {len(np.unique(y_all))} classes, selected_features={len(feature_names)}')
    return (x_all, y_all, label_mapping)

def clone_state_dict_cpu(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for (k, v) in state.items()}

def evaluate_personalized_models(dataset_splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], input_dim: int, output_dim: int, shared_feature_weights: List[np.ndarray], local_classifier_states: Dict[str, Dict[str, torch.Tensor]], initial_classifier_state: Dict[str, torch.Tensor], local_head_dir: Optional[str]=None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    y_true_all = []
    y_pred_all = []
    missing_local_heads = []
    for (domain_name, (x_train, y_train, x_test, y_test)) in dataset_splits.items():
        cid = str(domain_name).replace('domain_', '')
        if len(y_test) == 0:
            continue
        client_model = build_traffic_classifier(input_dim=input_dim, output_dim=output_dim)
        feature_params = list(client_model.features.parameters())
        if len(feature_params) != len(shared_feature_weights):
            raise ValueError(f'Shared feature parameter mismatch for client {cid}: {len(feature_params)} vs {len(shared_feature_weights)}')
        for (param, weight) in zip(feature_params, shared_feature_weights):
            param.data = torch.from_numpy(weight).to(param.device, dtype=param.data.dtype)
        classifier_state = local_classifier_states.get(cid)
        if classifier_state is None and local_head_dir is not None:
            local_head_path = os.path.join(local_head_dir, f'client_{cid}.pt')
            if os.path.exists(local_head_path):
                disk_state = torch.load(local_head_path, map_location='cpu')
                if isinstance(disk_state, dict):
                    classifier_state = disk_state
        if classifier_state is None:
            classifier_state = clone_state_dict_cpu(initial_classifier_state)
            missing_local_heads.append(cid)
        expected_state = client_model.classifier.state_dict()
        restored_state = {key: tensor.detach().cpu().to(dtype=expected_state[key].dtype) for (key, tensor) in classifier_state.items()}
        client_model.classifier.load_state_dict(restored_state, strict=True)
        for param in client_model.features.parameters():
            param.requires_grad = False
        if len(x_train) > 0:
            optimizer = torch.optim.Adam(client_model.classifier.parameters(), lr=0.001)
            criterion = torch.nn.CrossEntropyLoss()
            dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).long())
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True, drop_last=False)
            client_model.train()
            for (features, labels) in dataloader:
                optimizer.zero_grad()
                outputs = client_model(features)
                loss = criterion(outputs, labels)
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(client_model.classifier.parameters(), max_norm=1.0)
                optimizer.step()
        client_model.eval()
        with torch.no_grad():
            outputs = client_model(torch.from_numpy(x_test).float())
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
        y_true_all.append(np.asarray(y_test, dtype=np.int64))
        y_pred_all.append(preds.astype(np.int64))
    if not y_true_all:
        return (np.array([], dtype=np.int64), np.array([], dtype=np.int64), missing_local_heads)
    return (np.concatenate(y_true_all), np.concatenate(y_pred_all), missing_local_heads)

def summarize_detection_metrics(log_dir: str) -> Tuple[float, float]:
    attack_log_path = os.path.join(log_dir, 'attack_detection.csv')
    round_log_path = os.path.join(log_dir, 'round_metrics.csv')
    if not os.path.exists(attack_log_path) or not os.path.exists(round_log_path):
        return (0.0, 0.0)
    attack_df = pd.read_csv(attack_log_path)
    round_df = pd.read_csv(round_log_path)
    if attack_df.empty or round_df.empty:
        return (0.0, 0.0)
    merged = attack_df.merge(round_df[['round', 'num_clients_selected']], on='round', how='left')
    attack_rounds = merged[merged['true_attackers'] > 0].copy()
    benign_rounds = merged[merged['true_attackers'] == 0].copy()
    detection_rate = float(attack_rounds['detection_rate'].mean()) if not attack_rounds.empty else 0.0
    fpr_values = []
    for (_, row) in merged.iterrows():
        honest_selected = int(row['num_clients_selected']) - int(row['true_attackers'])
        if honest_selected > 0:
            fpr_values.append(float(row['false_positives']) / honest_selected)
    fpr = float(np.mean(fpr_values)) if fpr_values else 0.0
    attack_fprs = []
    target_rows = attack_rounds if not attack_rounds.empty else benign_rounds
    for (_, row) in target_rows.iterrows():
        honest_selected = int(row['num_clients_selected']) - int(row['true_attackers'])
        if honest_selected > 0:
            attack_fprs.append(float(row['false_positives']) / honest_selected)
    if attack_fprs:
        fpr = float(np.mean(attack_fprs))
    return (detection_rate, fpr)

class LoggingSimulationStrategy(fl.server.strategy.Strategy):

    def __init__(self, log_path, strategy=None, **kwargs):
        super().__init__()
        self.log_path = log_path
        if strategy is not None:
            self.strategy = strategy
        else:
            self.strategy = RLReputationStrategy(**kwargs)
        self.known_attackers = kwargs.get('known_attackers', [])
        self.reputation_history = []
        self.final_params = None
        self._ensure_log_file()

    def _ensure_log_file(self):
        d_name = os.path.dirname(self.log_path)
        if d_name:
            os.makedirs(d_name, exist_ok=True)

    def initialize_parameters(self, client_manager):
        return self.strategy.initialize_parameters(client_manager)

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        return self.strategy.configure_fit(server_round, parameters, client_manager)

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager):
        return self.strategy.configure_evaluate(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        agg_res = self.strategy.aggregate_fit(server_round, results, failures)
        if hasattr(self.strategy, 'aggregator') and self.strategy.aggregator:
            round_rep = []
            for (cid, data) in sorted(self.strategy.aggregator.clients.items()):
                proxy_cid = str(cid)
                actual_cid = getattr(self.strategy, 'proxy_to_client_id', {}).get(proxy_cid, proxy_cid)
                is_mal = getattr(self.strategy, 'client_attack_flags', {}).get(proxy_cid, False)
                q_val = float(data.get('reputation', 0.5))
                round_rep.append({'round': server_round, 'client_id': actual_cid, 'is_malicious': is_mal, 'reputation_score': q_val})
            self.reputation_history.extend(round_rep)
        if hasattr(self.strategy, 'current_global_weights') and self.strategy.current_global_weights is not None:
            self.final_params = self.strategy.current_global_weights
        elif agg_res[0] is not None:
            self.final_params = parameters_to_ndarrays(agg_res[0])
        return agg_res

    def aggregate_evaluate(self, server_round, results, failures):
        return self.strategy.aggregate_evaluate(server_round, results, failures)

    def evaluate(self, server_round, parameters):
        return self.strategy.evaluate(server_round, parameters)

def run_experiment(seed: int, scenario: str, method: str, data_path: str, log_dir: str, save_predictions: bool=False, track_reputation: bool=False) -> Dict[str, Any]:
    """Run a single experiment exactly like main.py"""
    set_seed(seed)
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    (x_all, y_all, label_mapping) = load_unsw_dataset(data_path, feature_k=None)
    benign_label = infer_benign_label(label_mapping)
    if scenario == 'delayed_activation':
        split_alpha = 0.05
    else:
        split_alpha = 0.1
    dataset_splits = create_non_iid_split(x_all, y_all, num_clients=NUM_CLIENTS, imbalance_alpha=split_alpha, train_ratio=0.85, seed=seed)
    known_attackers = [str(i) for i in range(NUM_CLIENTS - NUM_ATTACKERS, NUM_CLIENTS)]
    model_base = build_traffic_classifier(input_dim=x_all.shape[1], output_dim=int(np.max(y_all) + 1))
    init_params = ndarrays_to_parameters([val.detach().cpu().numpy() for val in model_base.features.parameters()])
    initial_classifier_state = clone_state_dict_cpu(model_base.classifier.state_dict())
    global_client_classifier_states: Dict[str, Dict[str, torch.Tensor]] = {}

    def load_classifier_state(cid: str):
        state = global_client_classifier_states.get(cid)
        if state is None:
            return clone_state_dict_cpu(initial_classifier_state)
        return clone_state_dict_cpu(state)

    def save_classifier_state(cid: str, state: Dict[str, torch.Tensor]):
        global_client_classifier_states[cid] = clone_state_dict_cpu(state)

    def client_fn(context):
        cid = str(context.node_config['partition-id'])
        (x_tr, y_tr, x_te, y_te) = dataset_splits[f'domain_{cid}']
        is_poison = False
        poison_type = 'label_flip'
        start_round = 1
        if scenario != 'benign':
            if cid in known_attackers:
                is_poison = True
                if scenario == 'label_flipping':
                    poison_type = 'label_flip'
                elif scenario == 'model_scaling':
                    poison_type = 'model_scaling'
                elif scenario == 'delayed_activation':
                    start_round = 15
        return SDNFlowerClient(model=build_traffic_classifier(input_dim=x_all.shape[1], output_dim=int(np.max(y_all) + 1)), x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te, domain_index=int(cid), poisoning_mode=is_poison, poison_type=poison_type, attack_start_round=start_round, benign_label=benign_label, client_id=cid, load_local_state_fn=load_classifier_state, save_local_state_fn=save_classifier_state, log_dir=log_dir).to_client()
    reputation_log_path = os.path.join(log_dir, 'reputation_log.csv')
    if method in ['AdaptiveGuard', 'pFL-IDS']:
        if scenario == 'benign':
            agg_config = {'c': 0.1, 'alpha': 0.6, 'penalty': -0.3, 'asr_weight': 0.3, 'warmup_rounds': 15, 'hard_filter_threshold': 0.3, 'asr_decay_threshold': 0.5, 'asr_decay_penalty': 0.3}
            warmup_rounds = 15
            use_reputation = False
        elif scenario == 'label_flipping':
            agg_config = {'c': 0.1, 'alpha': 0.6, 'penalty': -0.3, 'asr_weight': 0.3, 'warmup_rounds': 15, 'hard_filter_threshold': 0.3, 'asr_decay_threshold': 0.5, 'asr_decay_penalty': 0.3}
            warmup_rounds = 15
        elif scenario == 'model_scaling':
            agg_config = {'c': 0.1, 'alpha': 0.6, 'penalty': -0.3, 'asr_weight': 0.3, 'warmup_rounds': 15, 'hard_filter_threshold': 0.3, 'asr_decay_threshold': 0.5, 'asr_decay_penalty': 0.3}
            warmup_rounds = 15
        elif scenario == 'delayed_activation':
            agg_config = {'c': 0.1, 'alpha': 0.6, 'penalty': -0.3, 'asr_weight': 0.3, 'warmup_rounds': 15, 'hard_filter_threshold': 0.3, 'asr_decay_threshold': 0.5, 'asr_decay_penalty': 0.3}
            warmup_rounds = 15
        else:
            agg_config = {}
            warmup_rounds = 15
        if method == 'AdaptiveGuard':
            use_reputation = True
            min_fit_clients = 14
        else:
            use_reputation = False
            min_fit_clients = NUM_CLIENTS
        aggregator = RLReputationAggregator(**agg_config)
        strategy = LoggingSimulationStrategy(log_path=reputation_log_path, aggregator=aggregator, model_base=model_base, initial_parameters=init_params, validation_data=None, use_reputation=use_reputation, warmup_rounds=warmup_rounds, benign_label=benign_label, log_dir=log_dir, fraction_fit=0.5, min_fit_clients=NUM_CLIENTS, min_available_clients=NUM_CLIENTS, on_fit_config_fn=lambda r: {'server_round': r}, evaluate_metrics_aggregation_fn=None, known_attackers=known_attackers)
    else:
        bench_map = {'FedAvg': 'fedavg', 'Krum': 'trimmed_mean', 'Multi-Krum': 'multi_krum'}
        bench_strategy = create_simple_benchmark_strategy(bench_map[method], log_dir=log_dir, initial_parameters=init_params, fraction_fit=0.5, min_fit_clients=NUM_CLIENTS, min_available_clients=NUM_CLIENTS, on_fit_config_fn=lambda r: {'server_round': r})
        strategy = LoggingSimulationStrategy(log_path=reputation_log_path, strategy=bench_strategy, known_attackers=known_attackers)
    fl.simulation.start_simulation(client_fn=client_fn, num_clients=NUM_CLIENTS, config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS), strategy=strategy, client_resources={'num_cpus': 2, 'num_gpus': 1.0})
    if strategy.final_params is None:
        final_params = [val.detach().cpu().numpy() for val in model_base.features.parameters()]
    else:
        final_params = strategy.final_params
    (y_true, y_pred, missing_local_heads) = evaluate_personalized_models(dataset_splits=dataset_splits, input_dim=x_all.shape[1], output_dim=int(np.max(y_all) + 1), shared_feature_weights=final_params, local_classifier_states=global_client_classifier_states, initial_classifier_state=initial_classifier_state, local_head_dir=os.path.join(log_dir, 'local_heads'))
    if len(y_true) == 0:
        raise RuntimeError('No test predictions were produced during personalized evaluation.')
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    target_label = benign_label
    attack_idx = y_true != target_label
    benign_idx = y_true == target_label
    if np.sum(attack_idx) > 0:
        asr = float(np.mean(y_pred[attack_idx] == target_label))
    else:
        asr = 0.0
    (detection_rate, fpr) = summarize_detection_metrics(log_dir)
    if detection_rate == 0.0 and scenario == 'benign':
        detection_rate = 0.0
    if fpr == 0.0 and np.sum(benign_idx) > 0 and (method in ['FedAvg', 'Krum', 'Multi-Krum']):
        fpr = float(np.mean(y_pred[benign_idx] != target_label))
    result = {'seed': seed, 'scenario': scenario, 'method': method, 'macro_f1': macro_f1, 'weighted_f1': weighted_f1, 'asr': asr, 'detection_rate': detection_rate, 'fpr': fpr, 'y_val': y_true, 'y_pred': y_pred, 'reputation_history': strategy.reputation_history, 'missing_local_heads': missing_local_heads}
    return result

def task1():
    print('\n' + '=' * 80)
    print('TASK 1: MULTI-SEED EVALUATION')
    print('=' * 80)
    seeds = [42]
    scenarios = ['benign', 'label_flipping', 'model_scaling', 'delayed_activation']
    methods = ['pFL-IDS', 'AdaptiveGuard']
    raw_results = []
    for seed in seeds:
        print(f'\n--- SEED {seed} ---')
        for scenario in scenarios:
            print(f'  Scenario: {scenario}')
            for method in methods:
                print(f'    Method: {method}...', end='', flush=True)
                log_dir = os.path.join('defense_results', 'temp', f'{seed}_{scenario}_{method}')
                try:
                    res = run_experiment(seed=seed, scenario=scenario, method=method, data_path='data/UNSW_NB15_training-set.csv', log_dir=log_dir, save_predictions=False, track_reputation=False)
                    raw_results.append({'seed': seed, 'scenario': scenario, 'method': method, 'macro_f1': res['macro_f1'], 'weighted_f1': res['weighted_f1'], 'asr': res['asr'], 'detection_rate': res['detection_rate'], 'fpr': res['fpr']})
                    print(f" done. Macro-F1: {res['macro_f1']:.4f}")
                except Exception as e:
                    print(f' ERROR: {e}')
                    traceback.print_exc()
    raw_df = pd.DataFrame(raw_results)
    raw_df.to_csv(os.path.join('defense_results', 'multiseed_raw.csv'), index=False)
    print(f'\nSaved raw data to defense_results/multiseed_raw.csv')
    summary = []
    for scenario in scenarios:
        for method in methods:
            sub = raw_df[(raw_df['scenario'] == scenario) & (raw_df['method'] == method)]
            if len(sub) == 0:
                continue
            for metric in ['macro_f1', 'weighted_f1', 'asr', 'detection_rate', 'fpr']:
                mean_val = sub[metric].mean()
                std_val = sub[metric].std()
                summary.append({'scenario': scenario, 'method': method, 'metric': metric, 'mean': mean_val, 'std': std_val, 'latex': f'{mean_val:.4f} ± {std_val:.4f}'})
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join('defense_results', 'multiseed_summary.csv'), index=False)
    print('Saved summary to defense_results/multiseed_summary.csv')
    print('\n' + '=' * 80)
    print('TASK 1 COMPLETE')
    print('=' * 80)
    print('\nSummary statistics:')
    print(summary_df.to_string(index=False))

def task2():
    print('\n' + '=' * 80)
    print('TASK 2: CONFUSION MATRIX & PER-CLASS METRICS')
    print('=' * 80)
    seed = 42
    scenario = 'label_flipping'
    methods = ['AdaptiveGuard', 'FedAvg']
    all_perclass = []
    for method in methods:
        print(f'\nRunning {method}...')
        log_dir = os.path.join('defense_results', 'temp', f'task2_{method}')
        res = run_experiment(seed=seed, scenario=scenario, method=method, data_path='data/UNSW_NB15_training-set.csv', log_dir=log_dir, save_predictions=False, track_reputation=False)
        cm = confusion_matrix(res['y_val'], res['y_pred'])
        cm_df = pd.DataFrame(cm)
        cm_path = os.path.join('defense_results', f'confusion_matrix_{method}_LabelFlip.csv')
        cm_df.to_csv(cm_path, index=False, header=False)
        print(f'  Confusion matrix saved to {cm_path}')
        labels = np.unique(np.concatenate([res['y_val'], res['y_pred']]))
        precision = precision_score(res['y_val'], res['y_pred'], labels=labels, average=None, zero_division=0)
        recall = recall_score(res['y_val'], res['y_pred'], labels=labels, average=None, zero_division=0)
        f1 = f1_score(res['y_val'], res['y_pred'], labels=labels, average=None, zero_division=0)
        perclass_df = pd.DataFrame({'class': labels, 'precision': precision, 'recall': recall, 'f1': f1, 'method': method})
        all_perclass.append(perclass_df)
    combined = pd.concat(all_perclass, axis=0)
    combined_path = os.path.join('defense_results', 'perclass_f1_comparison.csv')
    combined.to_csv(combined_path, index=False)
    print(f'\nCombined per-class metrics saved to {combined_path}')
    print('\n' + '=' * 80)
    print('TASK 2 COMPLETE')
    print('=' * 80)

def task3():
    print('\n' + '=' * 80)
    print('TASK 3: REPUTATION EVOLUTION')
    print('=' * 80)
    seed = 42
    scenario = 'delayed_activation'
    method = 'AdaptiveGuard'
    print(f'\nRunning {method} on {scenario} (seed={seed})...')
    log_dir = os.path.join('defense_results', 'temp', 'task3')
    res = run_experiment(seed=seed, scenario=scenario, method=method, data_path='data/UNSW_NB15_training-set.csv', log_dir=log_dir, save_predictions=False, track_reputation=True)
    rep_df = pd.DataFrame(res['reputation_history'])
    rep_path = os.path.join('defense_results', 'reputation_evolution_delayed.csv')
    rep_df.to_csv(rep_path, index=False)
    print(f'\nReputation history saved to {rep_path}')
    print('\n' + '=' * 80)
    print('TASK 3 COMPLETE')
    print('=' * 80)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=int, default=1, choices=[1, 2, 3], help='Which task to run (1,2,3)')
    args = parser.parse_args()
    os.makedirs('defense_results', exist_ok=True)
    os.makedirs(os.path.join('defense_results', 'temp'), exist_ok=True)
    if args.task == 1:
        task1()
    elif args.task == 2:
        task2()
    elif args.task == 3:
        task3()
