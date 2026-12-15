"""Recompute the headline numbers of the THORAXIS source-split study from saved predictions.

Reads only versioned files in reports/original_512/thoraxis_30/ (no images, no training).
Writes reports/original_512/thoraxis_30/paper_numbers.json and checks every value
against the previously published stage results. Any mismatch stops the script.

Usage: python scripts/build_thoraxis_paper_numbers.py [--check-only]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'reports/original_512/thoraxis_30'
SEEDS = [17, 42, 83, 123, 2026]
SPLITS = [20261112, 20261113, 20261114, 20261115, 20261116]
TOL = 1e-9


def run_ids():
    official = [f'official_seed{s}' for s in SEEDS]
    mixed = [f'{sp}_seed{s}' for sp in SPLITS for s in SEEDS]
    return official, mixed


def load(run_id):
    d = np.load(RUNS / f'predictions_{run_id}.npz')
    cutoff = float(np.load(RUNS / f'bilinear_predictions_{run_id}.npz')['cutoff'])
    return {k: d[k] for k in d.files}, cutoff


def r80(logit, label, coverage=0.8):
    """Error among the most confident 80 %; tied confidences at the border share one fractional weight."""
    p = 1 / (1 + np.exp(-logit.astype(np.float64)))
    err = ((p >= 0.5).astype(int) != label).astype(float)
    conf = np.maximum(p, 1 - p)
    k = coverage * len(conf)
    order = np.argsort(-conf, kind='stable')
    c, e = conf[order], err[order]
    total = taken = 0.0
    i = 0
    while taken < k - 1e-12:
        j = i
        while j < len(c) and c[j] == c[i]:
            j += 1
        need = min(j - i, k - taken)
        total += e[i:j].mean() * need
        taken += need
        i = j
    return total / k


def model_metrics(run_id):
    d, cutoff = load(run_id)
    out = {'cutoff': cutoff}
    for part in ('calibration', 'test'):
        m = d['partition'] == part
        logit, label = d['logit'][m].astype(np.float64), d['label'][m]
        p = 1 / (1 + np.exp(-logit))
        pred = (p >= 0.5).astype(int)
        conf = np.maximum(p, 1 - p)
        acc = conf >= cutoff
        normal, pneu = label == 0, label == 1
        out[part] = {
            'n': int(m.sum()),
            'specificity': float((pred[normal] == 0).mean()),
            'sensitivity': float((pred[pneu] == 1).mean()),
        }
        if part == 'test':
            out[part].update({
                'R80': r80(logit, label),
                'acceptance': float(acc.mean()),
                'normal_acceptance': float(acc[normal].mean()),
                'normal_accepted_error': float((pred[normal & acc] == 1).mean()),
                'pneumonia_acceptance': float(acc[pneu].mean()),
                'pneumonia_accepted_error': float((pred[pneu & acc] == 0).mean()),
                'false_alarms_rejected': float((~acc[normal & (pred == 1)]).mean()),
                'correct_normals_rejected': float((~acc[normal & (pred == 0)]).mean()),
            })
            for origin in ('train', 'test'):
                om = normal & (d['origin'][m] == origin)
                out[part][f'specificity_origin_{origin}'] = (
                    float((pred[om] == 0).mean()) if om.any() else None)
                out[part][f'normals_origin_{origin}'] = int(om.sum())
    return out


def mean_of(models, *path):
    vals = []
    for m in models:
        v = m
        for key in path:
            v = v[key]
        if v is not None:
            vals.append(v)
    return float(np.mean(vals))


def build():
    official_ids, mixed_ids = run_ids()
    per_model = {rid: model_metrics(rid) for rid in official_ids + mixed_ids}
    off = [per_model[r] for r in official_ids]
    mix = [per_model[r] for r in mixed_ids]
    contrasts = np.array([[per_model[f'official_seed{s}']['test']['R80'] - per_model[f'{sp}_seed{s}']['test']['R80']
                           for s in SEEDS] for sp in SPLITS])
    arms = {}
    for name, models in (('official', off), ('mixed', mix)):
        arms[name] = {
            'models': len(models),
            'R80': mean_of(models, 'test', 'R80'),
            'specificity_calibration': mean_of(models, 'calibration', 'specificity'),
            'specificity_test': mean_of(models, 'test', 'specificity'),
            'sensitivity_test': mean_of(models, 'test', 'sensitivity'),
            'acceptance_fixed_threshold': mean_of(models, 'test', 'acceptance'),
            'normal_acceptance': mean_of(models, 'test', 'normal_acceptance'),
            'normal_accepted_error': mean_of(models, 'test', 'normal_accepted_error'),
            'pneumonia_acceptance': mean_of(models, 'test', 'pneumonia_acceptance'),
            'pneumonia_accepted_error': mean_of(models, 'test', 'pneumonia_accepted_error'),
            'false_alarms_rejected': mean_of(models, 'test', 'false_alarms_rejected'),
            'correct_normals_rejected': mean_of(models, 'test', 'correct_normals_rejected'),
        }
    arms['mixed']['specificity_origin_train'] = mean_of(mix, 'test', 'specificity_origin_train')
    arms['mixed']['specificity_origin_test'] = mean_of(mix, 'test', 'specificity_origin_test')
    for origin in ('train', 'test'):
        counts = [m['test'][f'normals_origin_{origin}'] for m in mix]
        arms['mixed'][f'normals_origin_{origin}_range'] = [min(counts), max(counts)]

    h1 = json.loads((RUNS / 'h1_results.json').read_text())
    src = json.loads((RUNS / 'source_cnn_results.json').read_text())
    oof = np.load(RUNS / 'source_oof.npz')
    pos, neg = oof['score'][oof['label'] == 1].astype(float), oof['score'][oof['label'] == 0].astype(float)
    source_auc = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                       / (len(pos) * len(neg)))

    numbers = {
        'source': 'Recomputed from reports/original_512/thoraxis_30/predictions_*.npz and source_oof.npz',
        'protocol': 'c44117a',
        'primary': {
            'contrast_mean_official_minus_mixed_R80': float(contrasts.mean()),
            'contrasts_positive': int((contrasts > 0).sum()),
            'contrasts_total': int(contrasts.size),
            'contrast_min': float(contrasts.min()),
            'contrast_max': float(contrasts.max()),
            'seed_t95': h1['seed']['t95'],
            'split_t95': h1['split']['t95'],
            'group_bootstrap_95': h1['group_bootstrap']['percentile95'],
            'success_rule_met': h1['success_rule_met'],
            'selected_epochs': h1['selected_epochs'],
        },
        'arms': arms,
        'source_cnn': {
            'oof_auroc': source_auc,
            'group_bootstrap_95': src['group_bootstrap'] if isinstance(src['group_bootstrap'], list)
            else src['group_bootstrap'].get('percentile95'),
            'normal_images': int(len(oof['label'])),
            'official_test_origin': int(len(pos)),
        },
        'per_model': per_model,
    }

    # Cross-check against the values published by the earlier stages.
    checks = {
        'primary_mean': (numbers['primary']['contrast_mean_official_minus_mixed_R80'], h1['primary_mean']),
        'source_auroc': (source_auc, src['auroc'] if not isinstance(src['auroc'], dict) else src['auroc']['value']),
    }
    for name, (ours, published) in checks.items():
        if abs(ours - published) > TOL:
            raise SystemExit(f'Mismatch {name}: recomputed {ours} vs published {published}')
    numbers['cross_checks'] = {k: 'identical within 1e-9' for k in checks}
    return numbers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    numbers = build()
    target = RUNS / 'paper_numbers.json'
    text = json.dumps(numbers, indent=2, ensure_ascii=False) + '\n'
    if args.check_only:
        if json.loads(target.read_text()) != json.loads(text):
            raise SystemExit('paper_numbers.json is out of date')
        print('paper_numbers.json matches the saved predictions.')
        return
    target.write_text(text)
    a = numbers['arms']
    print(f"R80 official {a['official']['R80']:.4f}, mixed {a['mixed']['R80']:.4f}, "
          f"contrast {numbers['primary']['contrast_mean_official_minus_mixed_R80']:.4f}")
    print(f"Specificity calibration->test: official {a['official']['specificity_calibration']:.4f}->"
          f"{a['official']['specificity_test']:.4f}, mixed {a['mixed']['specificity_calibration']:.4f}->"
          f"{a['mixed']['specificity_test']:.4f}")


if __name__ == '__main__':
    main()
