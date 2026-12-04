"""Reporting, plotting, and output IO for experiment runs."""

import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import jax.numpy as jnp


def report_step(step: int, n_models: int,
                training_mmd: float = None, alpha_opt: float = None):
    """Report single boosting step result."""
    parts = [f"[Step {step}/{n_models-1}]"]
    if training_mmd is not None:
        parts.append(f"train_MMD={training_mmd:.4f}")
    if alpha_opt is not None:
        parts.append(f"alpha_opt={alpha_opt:.4f}")
    print("  " + " ".join(parts))


def report_baseline(baseline_mmd: float, baseline_stats: dict = None):
    """Report baseline model metrics."""
    print(f"Baseline: MMD={baseline_mmd:.4f}", end="")
    if baseline_stats and 'f_score' in baseline_stats:
        print(f" F1={baseline_stats['f_score']:.3f}", end="")
    print()


def report_final(baseline_mmd: float, final_mmd: float, n_models: int, final_stats: dict = None):
    """Report final ensemble metrics."""
    improvement = baseline_mmd - final_mmd
    print(f"\nFinal: {n_models} models, MMD={final_mmd:.4f} (delta={improvement:+.4f})", end="")
    if final_stats and 'f_score' in final_stats:
        print(f" F1={final_stats['f_score']:.3f}", end="")
    print()


def report_gradient_snr(snr_info: dict):
    """Report gradient SNR metrics."""
    if snr_info:
        print(f"  SNR (proxy): {snr_info['snr']:.2f} " +
              f"(mean_norm={snr_info['mean_grad_norm']:.4f}, " +
              f"std_norm={snr_info['std_grad_norm']:.4f})")


def report_config(config: dict, dataset_name: str):
    """Report experiment configuration."""
    print(f"Experiment: Boosting on {dataset_name}")
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("="*80)


def report_circuit(gate_desc: str):
    """Report circuit structure."""
    print(f"Gate structure: {gate_desc}")


def report_kernel(sigma: float | list, n_ops: int, n_qubits: int):
    """Report kernel configuration."""
    sigmas = [sigma] if isinstance(sigma, (int, float)) else sigma
    print(f"Using Gaussian Kernel (n_ops={n_ops}, n_qubits={n_qubits}):")
    for s in sigmas:
        print(f"  - sigma={s:.8f}")
    ps = np.array([(1 - np.exp(-1 / 2 / sigma**2)) / 2 for sigma in sigmas])
    var_within = n_qubits * (ps * (1 - ps)).mean()
    var_between = (n_qubits ** 2) * np.var(ps)
    print("Expected sampled operator size:")
    for p in ps:
        print(f"  - p={n_qubits * p:.6f}, std={np.sqrt(n_qubits * p * (1 - p)):.6f}")
    print(f"  mean: {n_qubits * ps.mean():.6f}")
    print(f"  std: {np.sqrt(var_within + var_between):.6f}")


def report_acceptance(delta_mmd: float):
    """Report whether the new model improved the training MMD (models are always kept)."""
    if delta_mmd <= 0:
        print(f"  [WARNING] MMD worsened but kept (diagnostic, delta={delta_mmd:+.6f})")
    else:
        print(f"  [OK] MMD improved (delta={delta_mmd:+.6f})")


def report_metrics_table(baseline_stats: dict, ensemble_stats: dict, model_list: list = None, title: str = "FINAL METRICS"):
    """
    Report unified metrics table with all metrics (MMD, KL, validity, coverage, precision, recall, F1).
    
    Args:
        baseline_stats: Dict with baseline metrics
        ensemble_stats: Dict with ensemble metrics
        model_list: List of (name, stats_dict) tuples for individual models (optional)
        title: Table title
    """
    def _fmt(stats: dict, key: str, mode: str) -> str:
        if key not in stats or stats[key] is None:
            return "n/a"
        value = stats[key]
        import math
        if isinstance(value, float) and math.isnan(value):
            return "n/a"
        if mode == 'float4':
            return f"{value:.4f}"
        if mode == 'float3':
            return f"{value:.3f}"
        if mode == 'pct1':
            return f"{100*value:.1f}%"
        return str(value)

    stats_list = [baseline_stats, ensemble_stats]
    if model_list:
        stats_list.extend(stats for _, stats in model_list)
    include_tvd_exact = any(isinstance(stats, dict) and "tvd_exact" in stats for stats in stats_list)

    # Show concise, decision-relevant metrics
    headers = ["Model", "MMD", "TVD"]
    if include_tvd_exact:
        headers.append("TVD*")
    headers += ["Valid", "Cover", "F1"]

    def _row(name: str, stats: dict) -> list:
        row = [
            name,
            _fmt(stats, 'mmd', 'float4'),
            _fmt(stats, 'tvd', 'float3'),
        ]
        if include_tvd_exact:
            row.append(_fmt(stats, 'tvd_exact', 'float3'))
        row.extend([
            _fmt(stats, 'validity', 'pct1'),
            _fmt(stats, 'coverage', 'pct1'),
            _fmt(stats, 'f_score', 'pct1'),
        ])
        return row

    rows = [
        _row("Baseline", baseline_stats),
        _row("Ensemble", ensemble_stats),
    ]
    if model_list:
        for name, stats in model_list:
            rows.append(_row(name, stats))
    
    print(f"\n{title}")
    header_line = " | ".join(f"{h:<10}" for h in headers)
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        row_line = " | ".join(f"{str(v):<10}" for v in row)
        print(row_line)


# =============================================================================
# Logging and Output Management
# =============================================================================

class Logger:
    """Logger that writes to both console and file."""
    
    def __init__(self, log_file: Path, mode: str = 'w'):
        self.log_file = log_file
        self.terminal = sys.stdout
        
        # Create log file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.log_file, mode, buffering=1)  # Line buffered
    
    def write(self, message):
        """Write to both terminal and file."""
        self.terminal.write(message)
        self.file.write(message)
    
    def flush(self):
        """Flush both streams."""
        self.terminal.flush()
        self.file.flush()
    
    def close(self):
        """Close file handle."""
        if hasattr(self, 'file') and self.file:
            self.file.close()


class OutputManager:
    """Manages output directory and logging for a single run."""
    
    def __init__(self, base_dir: str = 'out', run_name: str = None,
                 log_dir: str | Path | None = None, log_filename: str = 'log.txt',
                 append_log: bool = False):
        """
        Initialize output manager.
        
        Args:
            base_dir: Base output directory
            run_name: Optional custom run name (defaults to timestamp)
            log_dir: Optional directory for log file. If None, uses run directory.
            log_filename: Log filename.
            append_log: Whether to append instead of overwrite.
        """
        self.base_dir = Path(base_dir)
        
        # Create unique run directory with timestamp
        if run_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_name = f"run_{timestamp}"
        
        self.run_dir = self.base_dir / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up logging
        self.log_file = (Path(log_dir) if log_dir is not None else self.run_dir) / log_filename
        log_mode = 'a' if append_log else 'w'
        self.logger = Logger(self.log_file, mode=log_mode)
        self.original_stdout = sys.stdout
        
        print(f"Output directory: {self.run_dir}")
        print(f"Log file: {self.log_file}")
        print("="*80)
    
    def __enter__(self):
        """Redirect stdout to logger."""
        sys.stdout = self.logger
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore stdout and close logger."""
        sys.stdout = self.original_stdout
        self.logger.close()
        
        if exc_type is None:
            print(f"\nRun completed. Results saved to: {self.run_dir}")
        else:
            print(f"\nRun failed with error. Log saved to: {self.log_file}")
    
    def get_path(self, filename: str) -> Path:
        """Get full path for a file in the run directory."""
        return self.run_dir / filename

    def save_config(self, config: dict):
        """Save configuration to JSON."""
        path = self.get_path('config.json')
        print(f"Saving config to {path}...")
        save_json(config, path)

    def save_results_csv(
        self,
        metrics_history: dict,
        baseline_stats: dict = None,
        summary_rows: list[dict] | None = None,
        filename: str = 'results.csv'
    ):
        """Save metrics history to CSV, with optional baseline and summary rows.

        Args:
            metrics_history: Per-step history dict (lists keyed by metric name).
            baseline_stats: Optional baseline metrics row written at step -1.
            summary_rows: Optional list of rows, each containing:
                - step: numeric step id (recommended negative values)
                - label: row label stored in 'model_label'
                - metrics: dict of metric_name -> value
            filename: CSV file name.
        """
        path = self.get_path(filename)
        print(f"Saving results to {path}...")
        import csv
        import math
        
        # Determine all unique keys (excluding 'step' which we handle separately)
        all_keys = set(metrics_history.keys())
        if baseline_stats:
            all_keys.update(baseline_stats.keys())
        if summary_rows:
            for row in summary_rows:
                metrics = row.get('metrics', {}) if isinstance(row, dict) else {}
                if isinstance(metrics, dict):
                    all_keys.update(metrics.keys())
            all_keys.add('model_label')
        all_keys.discard('step')  # Remove 'step' since we prepend it separately
        
        # Sort keys alphabetically
        sorted_keys = sorted(list(all_keys))
        header = ['step'] + sorted_keys
        
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            
            # 1. Baseline row (step -1)
            if baseline_stats:
                row = [-1]
                for k in sorted_keys:
                    if k == 'alpha':
                        row.append(1.0)
                    elif k == 'model_label':
                        row.append('baseline')
                    elif k in baseline_stats:
                        row.append(baseline_stats[k])
                    else:
                        row.append('')
                writer.writerow(row)

            # 2. Optional summary rows (e.g., data_only, fcfw variants, final ensemble)
            if summary_rows:
                for summary in summary_rows:
                    if not isinstance(summary, dict):
                        continue
                    step = summary.get('step', '')
                    label = summary.get('label', '')
                    metrics = summary.get('metrics', {})
                    if not isinstance(metrics, dict):
                        metrics = {}

                    row = [step]
                    for k in sorted_keys:
                        if k == 'alpha':
                            row.append('')
                        elif k == 'model_label':
                            row.append(label)
                        elif k in metrics:
                            v = metrics[k]
                            if hasattr(v, 'item'):
                                v = v.item()
                            if isinstance(v, float) and math.isnan(v):
                                row.append('nan')
                            else:
                                row.append(v)
                        else:
                            row.append('nan')
                    writer.writerow(row)
            
            # 3. History rows
            n_steps = len(metrics_history[list(metrics_history.keys())[0]])
            for i in range(n_steps):
                row = [i]
                for k in sorted_keys:
                    if k in metrics_history:
                        val = metrics_history[k][i]
                        # Handle JAX/NumPy types
                        if hasattr(val, 'item'): val = val.item()
                        row.append(val)
                    elif k == 'model_label':
                        row.append('ensemble_step')
                    else:
                        row.append('')
                writer.writerow(row)


def jax_json_serializer(obj):
    """JSON serializer for JAX/NumPy types."""
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(data: dict, path: Path):
    """Save dictionary to JSON with JAX support."""
    import json
    with open(path, 'w') as f:
        json.dump(data, f, indent=4, default=jax_json_serializer)
