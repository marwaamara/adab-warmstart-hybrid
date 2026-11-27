"""Generate all experiment notebooks. Run once after src/ is in place:

    python -m src._build_notebooks

Each notebook is intentionally thin — heavy lifting lives in src/.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from .config import DIRS, SEEDS

NB_DIR = DIRS['notebooks']


def _nb(cells: list) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3'}
    nb.metadata['language_info'] = {'name': 'python'}
    return nb


def md(s: str): return nbf.v4.new_markdown_cell(s.strip())
def py(s: str): return nbf.v4.new_code_cell(s.strip())


PATH_BOOT = '''
# Boot: make the project importable from /notebooks/
import sys, os
from pathlib import Path
HERE = Path(os.getcwd()).resolve()
ROOT = HERE.parent if HERE.name == 'notebooks' else HERE
sys.path.insert(0, str(ROOT))
print('Project root:', ROOT)
'''.strip()

ENV_SETUP = '''
# Reproducibility — fixed seeds, deterministic ops, env capture
from src.reproducibility import set_global_seed, capture_env
from src.config import DIRS, SEEDS, TRAIN_CONFIG, DATA_CONFIG
capture_env(str(DIRS['configs'] / 'environment.json'))
print('Seeds:', SEEDS)
print('Epochs:', TRAIN_CONFIG['epochs'], 'Batch:', TRAIN_CONFIG['batch_size'])
print('Top-K:', DATA_CONFIG['top_k_classes'], 'MaxLen:', DATA_CONFIG['max_seq_len'])
'''.strip()

DATA_PREP = '''
# Build (or load) the shared train/val/test split — same for every notebook.
from src.data import make_or_load_splits
splits = make_or_load_splits()
print('Train/Val/Test =',
      len(splits['train_idx']), '/', len(splits['val_idx']), '/', len(splits['test_idx']))
print('Classes:', splits['num_classes'])
'''.strip()


def _run_block(experiment_name: str, warmstart_from: str | None = None) -> str:
    ws = f"'{warmstart_from}'" if warmstart_from else 'None'
    return f'''
# Run all seeds — restart-safe (existing checkpoints are reloaded).
from src.experiment import run_multi_seed
EXPERIMENT = '{experiment_name}'
WARMSTART_FROM = {ws}
results = run_multi_seed(EXPERIMENT, warmstart_from=WARMSTART_FROM)
for r in results:
    print(f"seed={{r['seed']}}  acc={{r['accuracy']:.4f}}  f1w={{r['f1_weighted']:.4f}}  "
          f"f1m={{r['f1_macro']:.4f}}  params={{r['n_params']:,}}  "
          f"train_s={{r['train_time_s']:.0f}}")
'''.strip()


SUMMARY_BLOCK = '''
# Aggregate metrics across seeds (mean ± std, 95% CI when n_seeds > 1)
from src.reporting import collect_seed_metrics, summarize_experiment
df = collect_seed_metrics(EXPERIMENT)
display(df)
summary = summarize_experiment(df)
print('--- Summary ---')
for k, v in summary.items():
    print(f'  {k}: {v}')
'''.strip()

INSPECT_BLOCK = '''
# Inline previews of generated artifacts
from IPython.display import Image, display
from src.config import artifact_path
SEED0 = SEEDS[0]
for kind, suffix in [('plots', '_curves.png'),
                     ('plots', '_cm_norm.png'),
                     ('plots', '_pca.png')]:
    p = artifact_path(kind, EXPERIMENT, SEED0, suffix)
    try:
        display(Image(p))
    except Exception as e:
        print(f'(no {suffix} yet: {e})')
'''.strip()


def build_train_notebook(idx: int, experiment: str, title: str,
                         hypothesis: str, warmstart_from: str | None = None,
                         filename: str | None = None) -> str:
    cells = [
        md(f"# {idx:02d} — {title}\n\n**Experiment id:** `{experiment}`\n\n"
           f"{hypothesis}\n\n"
           "Outputs saved automatically to `models/`, `checkpoints/`, "
           "`metrics/`, `predictions/`, `confusion_matrices/`, `embeddings/`, "
           "`histories/`, `plots/`, `logs/`, `configs/`.\n\n"
           "**Restart-safe:** rerunning a seed that has a saved best checkpoint "
           "will reload it instead of retraining."),
        py(PATH_BOOT),
        py(ENV_SETUP),
        py(DATA_PREP),
        md("## Train (all seeds)"),
        py(_run_block(experiment, warmstart_from)),
        md("## Aggregate across seeds"),
        py(SUMMARY_BLOCK),
        md("## Inspect first-seed artifacts"),
        py(INSPECT_BLOCK),
    ]
    nb = _nb(cells)
    out = NB_DIR / (filename or f"{idx:02d}_{experiment.replace('+', '_').replace('-', '_')}.ipynb")
    nbf.write(nb, str(out))
    return str(out)


def build_final_comparison_notebook() -> str:
    cells = [
        md("# 99 — Final Comparison & Publication Artifacts\n\n"
           "Loads metrics from all experiments **across all top-K variants** "
           "(top50, top100) and produces:\n"
           "* `results_summary/final_comparison_{variant}.csv` / `.json` / `.txt`\n"
           "* `tables/main_table_{variant}.tex` & `tables/ablation_table_{variant}.tex`\n"
           "* Publication-ready bar charts including CER/WER.\n"
           "* Scratch-vs-Warmstart loss-overlay figures per variant.\n\n"
           "Metrics reported: accuracy, F1-w, F1-m, **CER and WER** (Levenshtein "
           "on Arabic word strings, in the convention of "
           "*Molavi & BabaAli, Neural Computing and Applications, 2024*)."),
        py(PATH_BOOT),
        md("## 1. Per-variant summaries + LaTeX tables"),
        py('''
import os
import pandas as pd
from src.config import EXPERIMENT_NAMES, DIRS, DATA_CONFIG
from src.reporting import (
    build_master_summary, write_summary_artifacts, save_latex_tables,
)

# Detect which variants have artifacts on disk
variants_present = sorted({
    p.name for p in DIRS['data_splits'].iterdir() if p.is_dir() and p.name.startswith('top')
})
print('Variants found:', variants_present)

summaries = {}
for v in variants_present:
    DATA_CONFIG['top_k_classes'] = int(v.replace('top', ''))
    master = build_master_summary(EXPERIMENT_NAMES)
    summaries[v] = master
    print(f'\\n=== {v.upper()} ===')
    display(master)
    paths = write_summary_artifacts(master)
    # rename to variant-suffixed
    for kind, p in paths.items():
        new = p.parent / f'final_comparison_{v}{p.suffix}'
        p.rename(new)
        print(f'  saved {new.name}')
    tex = save_latex_tables(master)
    for kind, p in tex.items():
        new = p.parent / f'{p.stem}_{v}{p.suffix}'
        p.rename(new)
        print(f'  LaTeX → {new.name}')
'''.strip()),
        md("## 2. Combined bar charts — accuracy & F1 across variants"),
        py('''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def grouped_bar(metric_mean: str, metric_std: str, title: str, ylabel: str,
                ylim=(0, 1), color_a='steelblue', color_b='seagreen', fname=None):
    if not summaries:
        return
    variants_list = list(summaries.keys())
    first = summaries[variants_list[0]]
    labels = first['experiment'].tolist()
    n = len(labels)
    xs = np.arange(n)
    width = 0.36 if len(variants_list) > 1 else 0.6
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, v in enumerate(variants_list):
        df = summaries[v].set_index('experiment').reindex(labels).reset_index()
        means = df[metric_mean].fillna(0).values
        stds  = df[metric_std].fillna(0).values
        offset = (i - (len(variants_list) - 1) / 2) * width
        ax.bar(xs + offset, means, width, yerr=stds, capsize=3,
               label=v.upper(), edgecolor='black')
        for x, y in zip(xs + offset, means):
            ax.text(x, y + 0.01, f'{y:.3f}', ha='center', fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_ylabel(ylabel); ax.set_ylim(*ylim); ax.set_title(title)
    ax.legend(); plt.tight_layout()
    if fname:
        fig.savefig(DIRS['plots'] / fname, dpi=180, bbox_inches='tight')
    display(fig); plt.close(fig)

grouped_bar('accuracy_mean',    'accuracy_std',    'Accuracy comparison',
            'Test accuracy (mean ± std)', fname='99_accuracy_comparison.png')
grouped_bar('f1_weighted_mean', 'f1_weighted_std', 'F1 (weighted) comparison',
            'Test F1 (weighted)', fname='99_f1weighted_comparison.png')
'''.strip()),
        md("## 3. CER and WER (paper-aligned)"),
        py('''
def grouped_bar_percent(metric_mean, metric_std, title, ylabel, fname):
    """Same as grouped_bar but multiplies by 100 for % display."""
    if not summaries:
        return
    variants_list = list(summaries.keys())
    first = summaries[variants_list[0]]
    labels = first['experiment'].tolist()
    n = len(labels); xs = np.arange(n)
    width = 0.36 if len(variants_list) > 1 else 0.6
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, v in enumerate(variants_list):
        df = summaries[v].set_index('experiment').reindex(labels).reset_index()
        means = (df[metric_mean].fillna(0).values) * 100
        stds  = (df[metric_std].fillna(0).values) * 100
        offset = (i - (len(variants_list) - 1) / 2) * width
        ax.bar(xs + offset, means, width, yerr=stds, capsize=3,
               label=v.upper(), edgecolor='black')
        for x, y in zip(xs + offset, means):
            ax.text(x, y + 0.3, f'{y:.2f}', ha='center', fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(); plt.tight_layout()
    fig.savefig(DIRS['plots'] / fname, dpi=180, bbox_inches='tight')
    display(fig); plt.close(fig)

grouped_bar_percent('cer_mean', 'cer_std',
                    'Character Error Rate (CER) — Levenshtein on Arabic strings',
                    'CER [%]', '99_cer_comparison.png')
grouped_bar_percent('wer_mean', 'wer_std',
                    'Word Error Rate (WER) = mismatched samples / N',
                    'WER [%]', '99_wer_comparison.png')
'''.strip()),
        md("## 4. Scratch-vs-Warmstart loss & accuracy overlays"),
        py('''
from src._loss_overlay import make_overlay
from IPython.display import Image, display as idisplay
for v in variants_present:
    p = make_overlay(variant=v)
    if p:
        idisplay(Image(str(p)))
'''.strip()),
        md("## 5. Parameter count & training-time comparison"),
        py('''
grouped_bar('n_params',           None,                'Parameter count',
            '# parameters', ylim=None,
            fname='99_params_comparison.png') if False else None

# Simpler one-variant-at-a-time view
fig, ax = plt.subplots(figsize=(10, 4))
first_v = variants_present[0]
m = summaries[first_v]
xs = np.arange(len(m))
ax.bar(xs, m['n_params'].fillna(0).values, color='slategray', edgecolor='black')
ax.set_xticks(xs); ax.set_xticklabels(m['experiment'], rotation=20, ha='right')
ax.set_ylabel('# parameters'); ax.set_title(f'Model size ({first_v.upper()})')
plt.tight_layout()
fig.savefig(DIRS['plots'] / '99_params_comparison.png', dpi=180, bbox_inches='tight')
display(fig); plt.close(fig)
'''.strip()),
        md("## 6. Hypothesis check"),
        py('''
print('Hypothesis: *Transformer-based hybrids underperform from scratch on'
      ' limited Arabic handwriting data, but become highly effective when'
      ' initialized from a pretrained CNN-BiGRU feature extractor.*\\n')

for v, m in summaries.items():
    mm = m.set_index('experiment')
    try:
        scratch = mm.loc['Hybrid-GRU-Scratch+Aug', 'accuracy_mean']
        warm    = mm.loc['Hybrid-GRU-Warmstart+Aug', 'accuracy_mean']
        base    = mm.loc['CNN-BiGRU+Aug', 'accuracy_mean']
    except KeyError:
        print(f'[{v}] missing experiments — skip'); continue
    d_scr = warm - scratch
    d_bas = warm - base
    verdict = '✓ SUPPORTED' if d_scr > 0 and d_bas > 0 else '✗ NOT supported'
    print(f'[{v}] CNN-BiGRU={base:.4f}  Hybrid-Scratch={scratch:.4f}  '
          f'Hybrid-Warmstart={warm:.4f}  '
          f'(Δscr={d_scr:+.4f}, Δbase={d_bas:+.4f})  {verdict}')
'''.strip()),
    ]
    nb = _nb(cells)
    out = NB_DIR / '99_Final_Comparison.ipynb'
    nbf.write(nb, str(out))
    return str(out)


def build_khatt_notebook(idx: int, experiment: str, title: str,
                         hypothesis: str, warmstart_from: str | None = None,
                         filename: str | None = None) -> str:
    ws = f"'{warmstart_from}'" if warmstart_from else 'None'
    cells = [
        md(f"# {idx:02d} — {title}\n\n**Experiment id:** `{experiment}`\n"
           f"**Dataset:** Online-KHATT (character-level CTC seq2seq)\n\n"
           f"{hypothesis}\n\n"
           "Metrics: **CER** + **WER** computed exactly as in *Molavi & "
           "BabaAli (NCA 2024)* — character-level Levenshtein for CER, "
           "word-level Levenshtein for WER (split on whitespace).\n\n"
           "Set `KHATT_ROOT` env var if the dataset is not at the default "
           "`<project parent>/online_khatt/` location."),
        py(PATH_BOOT),
        py('''
from src.reproducibility import set_global_seed, capture_env
from src.config import DIRS, SEEDS, TRAIN_CONFIG
capture_env(str(DIRS['configs'] / 'environment.json'))
print('Seeds:', SEEDS, ' Epochs:', TRAIN_CONFIG['epochs'])
'''.strip()),
        py('''
# Build (or load) the shared KHATT split + features cache.
from src.khatt_data import make_or_load_khatt_splits
data = make_or_load_khatt_splits()
print('Train / Val / Test =', data['meta']['n_train'], '/',
      data['meta']['n_val'], '/', data['meta']['n_test'])
print('Vocab size (incl. blank):', len(data['vocab']),
      ' | max_T =', data['meta']['max_T'],
      ' | max_C =', data['meta']['max_C'])
'''.strip()),
        md("## Train (all seeds)"),
        py(f'''
from src.khatt_experiment import run_khatt_multi_seed
EXPERIMENT = '{experiment}'
WARMSTART_FROM = {ws}
results = run_khatt_multi_seed(EXPERIMENT, warmstart_from=WARMSTART_FROM)
for r in results:
    print(f"seed={{r['seed']}}  CER={{r['cer']:.4f}}  WER={{r['wer']:.4f}}  "
          f"params={{r['n_params']:,}}  train_s={{r['train_time_s']:.0f}}")
'''.strip()),
        md("## Aggregate across seeds"),
        py(f'''
import json, glob, os, numpy as np
from src.config import DIRS
safe = EXPERIMENT.replace('+', '_').replace('/', '_')
rows = []
for p in sorted(glob.glob(str(DIRS['metrics'] / f'{{safe}}__khatt__seed*.json'))):
    with open(p, 'r', encoding='utf-8') as f:
        rows.append(json.load(f))
import pandas as pd
df = pd.DataFrame(rows)
display(df[['seed', 'cer', 'wer', 'n_params', 'train_time_s', 'epochs_run']])
print(f"CER {{df['cer'].mean():.4f}} ± {{df['cer'].std(ddof=1):.4f}}")
print(f"WER {{df['wer'].mean():.4f}} ± {{df['wer'].std(ddof=1):.4f}}")
'''.strip()),
    ]
    nb = _nb(cells)
    out = NB_DIR / (filename or f"{idx:02d}_KHATT_{experiment.replace('+', '_').replace('-', '_')}.ipynb")
    nbf.write(nb, str(out))
    return str(out)


KHATT_SPEC = [
    (6, 'CNN-BiGRU-CTC',
     'KHATT — CNN-BiGRU-CTC baseline',
     'Train a CNN-BiGRU with a CTC head on Online-KHATT. Serves both as the '
     'baseline on this dataset AND as the warm-start source for notebook 08.',
     None,
     '06_KHATT_CNN_BiGRU_CTC.ipynb'),
    (7, 'Hybrid-GRU-CTC-Scratch',
     'KHATT — Hybrid CNN-BiGRU-Transformer CTC from scratch (control)',
     'Train the full Hybrid CTC model end-to-end from scratch. Expected to '
     'underperform notebook 06 — same pattern we observed on ADAB, but here '
     'using CER/WER as the metrics, directly aligned with Molavi & BabaAli '
     '(2024).',
     None,
     '07_KHATT_Hybrid_CTC_Scratch.ipynb'),
    (8, 'Hybrid-GRU-CTC-Warmstart',
     'KHATT — Hybrid CTC warm-started from notebook 06 (proposed method)',
     '**Proposed method.** Loads the trained CNN-BiGRU-CTC checkpoint from '
     'notebook 06, transfers the matching conv1/bn1/conv2/bn2/rnn1/rnn2 '
     'weights into the CTC Hybrid (classifier head is NOT transferred since '
     'the projection/transformer/head layers do not exist in the source), '
     'and fine-tunes end-to-end.',
     'CNN-BiGRU-CTC',
     '08_KHATT_Hybrid_CTC_Warmstart.ipynb'),
]


SPEC = [
    (1, 'CNN-BiGRU+Aug',
     'CNN-BiGRU baseline (with augmentation)',
     'Train a CNN-BiGRU baseline. This serves both as a strong baseline AND as the '
     'pretrained feature extractor for the warm-started Hybrid in notebook 04.',
     None,
     '01_CNN_BiGRU_Aug.ipynb'),
    (2, 'CNN-BiLSTM+Aug',
     'CNN-BiLSTM baseline (with augmentation)',
     'Same protocol as 01 but with a BiLSTM backbone. Used (a) as an LSTM ablation '
     'baseline and (b) as the pretrained feature extractor for the warm-started '
     'Hybrid-LSTM in notebook 05.',
     None,
     '02_CNN_BiLSTM_Aug.ipynb'),
    (3, 'Hybrid-GRU-Scratch+Aug',
     'Hybrid CNN-BiGRU-Transformer trained FROM SCRATCH',
     'Critical control experiment. Demonstrates that on limited data, training the '
     'CNN+BiGRU+Transformer hybrid end-to-end from scratch underperforms the simpler '
     'CNN-BiGRU baseline despite having more parameters.',
     None,
     '03_Hybrid_GRU_Scratch.ipynb'),
    (4, 'Hybrid-GRU-Warmstart+Aug',
     'Hybrid CNN-BiGRU-Transformer — WARM-STARTED (proposed method)',
     'Loads the trained CNN+BiGRU weights from notebook 01 into the matching layers '
     'of the Hybrid, then fine-tunes end-to-end. The classifier head is NOT '
     'transferred. **This is the proposed final method.**',
     'CNN-BiGRU+Aug',
     '04_Hybrid_GRU_Warmstart.ipynb'),
    (5, 'Hybrid-LSTM-Warmstart+Aug',
     'Hybrid CNN-BiLSTM-Transformer — WARM-STARTED (ablation)',
     'Same warm-start protocol as 04 but with the BiLSTM backbone. Used in the '
     'ablation study to compare GRU vs.\\ LSTM in the warm-started regime.',
     'CNN-BiLSTM+Aug',
     '05_Hybrid_LSTM_Warmstart.ipynb'),
]


def main():
    written = []
    for spec in SPEC:
        idx, exp, title, hyp, warm, fn = spec
        written.append(build_train_notebook(idx, exp, title, hyp, warm, fn))
    for spec in KHATT_SPEC:
        idx, exp, title, hyp, warm, fn = spec
        written.append(build_khatt_notebook(idx, exp, title, hyp, warm, fn))
    written.append(build_final_comparison_notebook())
    for w in written:
        print('wrote', w)


if __name__ == '__main__':
    main()
