"""Multi-seed aggregation, summary CSV/TXT, and LaTeX-table exports."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DIRS, SEEDS, artifact_path


METRIC_KEYS = (
    'accuracy', 'precision_weighted', 'recall_weighted',
    'f1_weighted', 'f1_macro', 'cer', 'wer',
)


def collect_seed_metrics(experiment: str, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        path = Path(artifact_path('metrics', experiment, seed, '.json'))
        if not path.exists():
            continue
        with open(path, 'r', encoding='utf-8') as f:
            m = json.load(f)
        row = {'experiment': experiment, 'seed': seed}
        row.update({k: m.get(k) for k in METRIC_KEYS})
        row['n_params']  = m.get('n_params')
        row['train_time_s'] = m.get('train_time_s')
        row['inference_ms_per_sample'] = m.get('inference_ms_per_sample')
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_experiment(df: pd.DataFrame) -> dict:
    """mean ± std + 95% CI from t-distribution for each metric."""
    from scipy import stats  # lazy import
    out = {'experiment': df['experiment'].iloc[0] if not df.empty else '',
           'n_seeds': len(df)}
    for k in METRIC_KEYS:
        vals = df[k].dropna().astype(float).values
        if len(vals) == 0:
            out[f'{k}_mean'] = None; out[f'{k}_std'] = None
            out[f'{k}_ci95_low'] = None; out[f'{k}_ci95_high'] = None
            continue
        mean = float(vals.mean()); std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        if len(vals) > 1:
            ci = stats.t.interval(0.95, len(vals) - 1, loc=mean,
                                  scale=std / np.sqrt(len(vals)))
            out[f'{k}_ci95_low'] = float(ci[0]); out[f'{k}_ci95_high'] = float(ci[1])
        else:
            out[f'{k}_ci95_low'] = mean; out[f'{k}_ci95_high'] = mean
        out[f'{k}_mean'] = mean; out[f'{k}_std'] = std
    out['n_params'] = float(df['n_params'].iloc[0]) if 'n_params' in df.columns and not df.empty else None
    out['train_time_s_mean'] = float(df['train_time_s'].mean()) if 'train_time_s' in df else None
    out['inference_ms_per_sample_mean'] = float(df['inference_ms_per_sample'].mean()) \
        if 'inference_ms_per_sample' in df else None
    return out


def build_master_summary(experiments: list[str], seeds=SEEDS) -> pd.DataFrame:
    summaries = []
    for exp in experiments:
        df = collect_seed_metrics(exp, seeds)
        if df.empty:
            summaries.append({'experiment': exp, 'n_seeds': 0})
            continue
        summaries.append(summarize_experiment(df))
    return pd.DataFrame(summaries)


def write_summary_artifacts(master: pd.DataFrame) -> dict[str, Path]:
    out_dir = DIRS['results_summary']
    csv_p = out_dir / 'final_comparison.csv'
    json_p = out_dir / 'final_comparison.json'
    txt_p = out_dir / 'final_comparison.txt'
    master.to_csv(csv_p, index=False)
    master.to_json(json_p, orient='records', indent=2)
    with open(txt_p, 'w', encoding='utf-8') as f:
        f.write(master.to_string(index=False))
    return {'csv': csv_p, 'json': json_p, 'txt': txt_p}


def _fmt_mean_std(mean, std):
    if mean is None or pd.isna(mean):
        return '-'
    s = std if std is not None and not pd.isna(std) else 0.0
    return f"{mean:.3f} $\\pm$ {s:.3f}"


def latex_main_table(master: pd.DataFrame,
                     caption: str = ('Test-set results, mean$\\pm$std over '
                                     'seeds. CER and WER follow the convention '
                                     'of Molavi \\& BabaAli (2024), computed on '
                                     'Arabic word strings.'),
                     label: str = 'tab:main') -> str:
    """Paper-aligned columns: Acc, F1-w, F1-m, CER, WER, #params."""
    df = pd.DataFrame({
        'Model': master['experiment'],
        'Acc':   master.apply(lambda r: _fmt_mean_std(r.get('accuracy_mean'),
                                                       r.get('accuracy_std')), axis=1),
        'F1 (w)': master.apply(lambda r: _fmt_mean_std(r.get('f1_weighted_mean'),
                                                        r.get('f1_weighted_std')), axis=1),
        'F1 (m)': master.apply(lambda r: _fmt_mean_std(r.get('f1_macro_mean'),
                                                        r.get('f1_macro_std')), axis=1),
        'CER [\\%]': master.apply(
            lambda r: _fmt_mean_std((r.get('cer_mean') or 0) * 100,
                                     (r.get('cer_std') or 0) * 100), axis=1),
        'WER [\\%]': master.apply(
            lambda r: _fmt_mean_std((r.get('wer_mean') or 0) * 100,
                                     (r.get('wer_std') or 0) * 100), axis=1),
        'Params': master['n_params'].apply(
            lambda x: '-' if x is None or pd.isna(x) else f"{int(x):,}"),
    })
    body = df.to_latex(index=False, escape=False, column_format='lccccccr')
    return (
        '\\begin{table*}[t]\n'
        '\\centering\n'
        f'\\caption{{{caption}}}\n'
        f'\\label{{{label}}}\n'
        f'{body}'
        '\\end{table*}\n'
    )


def latex_ablation_table(master: pd.DataFrame) -> str:
    return latex_main_table(
        master,
        caption=('Ablation: transformer hybrid models — scratch vs.\\ warm-start, '
                 'GRU vs.\\ LSTM backbones.'),
        label='tab:ablation')


def save_latex_tables(master: pd.DataFrame) -> dict[str, Path]:
    out_dir = DIRS['tables']
    main_p = out_dir / 'main_table.tex'
    abl_p  = out_dir / 'ablation_table.tex'
    main_p.write_text(latex_main_table(master), encoding='utf-8')
    abl_p.write_text(latex_ablation_table(master), encoding='utf-8')
    return {'main': main_p, 'ablation': abl_p}
