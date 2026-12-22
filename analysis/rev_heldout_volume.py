"""Analysis added in revision (post hoc): volume agreement on the BHSD test set by provenance of each probe network.

The selected networks (v2, v3b) were defined after BHSD test results were known (see the protocol amendments), so their BHSD
results are post hoc and optimistic. This script tabulates, for every network and for total and intraparenchymal (IPH) volume,
the agreement statistics already reported for the selected networks next to those of the prespecified networks (v1, v2-PM, v3),
which were evaluated at their fixed final epoch without test-based selection.

Existing quantities are re-derived from the per-scan files and checked against the delivered outputs; the only new quantities
are the IPH class-volume statistics of the prespecified v3 network and the milliliter limits of agreement of v3.
Bootstrap: 10,000 scan-level resamples, seed 20261217 (new quantities only; delivered intervals are reused for existing ones).
"""
import json, ast
import numpy as np, pandas as pd
from common import *

rng = np.random.default_rng(20261217)
B = 10000
v1 = pd.read_csv(E / 'neurocare_neuroimaging_advanced_20261021/per_scan_quantitative_metrics.csv').set_index('case_id')
v2 = pd.read_csv(E / 'neurocare_v2_20261021/hemorrhage_v2/v2_metrics.csv'); v2b = v2[v2.dataset == 'BHSD_test'].set_index('case_id')
nm = pd.read_csv(E / 'neurocare_v2_20261021/hemorrhage_v2/ablation_no_postmask.csv').set_index('case_id')
v3 = pd.read_csv(E / 'v3_subtypes/v3/v3_bhsd_test_metrics.csv').set_index('case_id')
v3b = pd.read_csv(E / 'v3_subtypes/v3b/v3b_bhsd_test_metrics.csv').set_index('case_id')
k = sorted(v1.index); assert len(k) == 96 and all(set(d.index) >= set(k) for d in (v2b, nm, v3, v3b))
y = v1.loc[k, 'reference_volume_ml'].values
for d, c in ((v2b, 'ref_ml'), (nm, 'ref_ml'), (v3, 'ANY_ref_ml'), (v3b, 'ANY_ref_ml')):
    assert np.allclose(d.loc[k, c].values, y, atol=1e-6)
assert np.allclose(v3.loc[k, 'IPH_ref_ml'].values, v3b.loc[k, 'IPH_ref_ml'].values, atol=1e-9)
qcids = set(json.load(open(E / 'neurocare_qc_gate_20261021/QC_gate_results.json'))['flagged_ids'])
acc = np.array([c not in qcids for c in k]); assert acc.sum() == 95
assert (v3.loc[k, 'qc_flag'].astype(bool).values == ~acc).all() and (v3b.loc[k, 'qc_flag'].astype(bool).values == ~acc).all()


def boot_icc(p, r):
    n = len(p); out = []
    for _ in range(B):
        i = rng.integers(0, n, n); out.append(icc_a1(p[i], r[i]))
    return [float(v) for v in np.nanpercentile(out, [2.5, 97.5])]


def kappa2(a, b):
    cats = sorted(set(a) | set(b)); n = len(a)
    po = float(np.mean(np.asarray(a) == np.asarray(b)))
    pe = sum((np.asarray(a) == c).mean() * (np.asarray(b) == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def at30(ref, pred):
    r = ref >= 30; p = pred >= 30
    return dict(ref_ge30=int(r.sum()), tp=int((r & p).sum()), fn=int((r & ~p).sum()), tn=int((~r & ~p).sum()), fp=int((~r & p).sum()),
                misclassified=int((r != p).sum()), kappa=float(kappa2(r, p)))


def bins3(ref, pred):
    rb = np.digitize(ref, [30, 80]); pb = np.digitize(pred, [30, 80])
    return dict(agree=int((rb == pb).sum()), kappa=float(kappa2(rb, pb)))


def summarise(pred, ref, new_ci):
    a = agree(pred, ref)
    out = dict(n=int(len(ref)), ICC=float(a['ICC']), bias=float(a['bias']), LoA_lo=float(a['LoA_lo']), LoA_hi=float(a['LoA_hi']),
               LoA_width=float(a['LoA_hi'] - a['LoA_lo']), MAE=float(a['MAE']), at30=at30(ref, pred), bins_30_80=bins3(ref, pred))
    if new_ci:
        out['ICC_ci'] = boot_icc(np.asarray(pred, float), np.asarray(ref, float))
    return out


NETS = [  # label, status, prediction column source, held-out description
    ('v1', 'prespecified', v1.loc[k, 'prediction_volume_ml'].values, 'v1'),
    ('v2-PM', 'prespecified', v2b.loc[k, 'pred_ml'].values, 'v2 prespecified'),
    ('v2', 'post hoc', nm.loc[k, 'pred_ml'].values, 'v2 no post-mask'),
    ('v3 (any class)', 'prespecified', v3.loc[k, 'ANY_pred_ml'].values, 'v3 (any)'),
    ('v3b (any class)', 'post hoc', v3b.loc[k, 'ANY_pred_ml'].values, 'v3b (any)'),
]
BA = pd.read_csv(OUT / 'tables/bhsd_agreement_full.csv'); T30 = pd.read_csv(OUT / 'tables/bhsd_threshold30.csv')
R = dict(total=[], iph=[])
for lab, status, pred, key in NETS:
    for cohort, sel in (('all 96', np.ones(96, bool)), ('QC-accepted 95', acc)):
        s = summarise(pred[sel], y[sel], new_ci=False)
        d = BA[(BA.model == key) & (BA.cohort == cohort)].iloc[0]; t = T30[(T30.model == key) & (T30.cohort == cohort)].iloc[0]
        # the re-derived values must equal the delivered ones
        assert abs(s['ICC'] - d.ICC) < 1e-9 and abs(s['bias'] - d.bias) < 1e-9 and abs(s['LoA_lo'] - d.LoA_lo) < 1e-9 and abs(s['LoA_hi'] - d.LoA_hi) < 1e-9, (lab, cohort)
        assert s['at30']['misclassified'] == int(t.misclassified) and abs(s['at30']['kappa'] - t.kappa) < 1e-9, (lab, cohort)
        s['ICC_ci'] = [float(v) for v in ast.literal_eval(d.ICC_ci)]   # delivered interval (10,000 resamples)
        R['total'].append(dict(network=lab, status=status, cohort=cohort, **s))
# intraparenchymal class volume: prespecified v3 (new) and post hoc v3b (delivered)
TC = json.load(open(OUT / 'thresholds_clinical.json')); X3 = json.load(open(OUT / 'extra_checks3.json'))
for lab, status, d in (('v3', 'prespecified', v3), ('v3b', 'post hoc', v3b)):
    for cohort, sel in (('all 96', np.ones(96, bool)), ('QC-accepted 95', acc)):
        ref = d.loc[k, 'IPH_ref_ml'].values[sel]; pred = d.loc[k, 'IPH_pred_ml'].values[sel]
        s = summarise(pred, ref, new_ci=(lab == 'v3'))
        if lab == 'v3b':
            g = 'gated' if cohort != 'all 96' else 'all'
            assert abs(s['ICC'] - TC[g]['iph_v3b_icc']) < 1e-9 and s['at30']['misclassified'] == TC[g]['iph_v3b_30']['misclassified'] and abs(s['at30']['kappa'] - TC[g]['iph_v3b_30']['kappa']) < 1e-9
            if g == 'gated':
                assert abs(s['ICC'] - X3['v3b_class_icc_gated']['IPH'][0]) < 1e-9
                s['ICC_ci'] = X3['v3b_class_icc_gated']['IPH'][1:]
            else:
                sv = pd.read_csv(OUT / 'tables/bhsd_v3b_subtype_volume.csv').set_index('sub')
                s['ICC_ci'] = [float(v) for v in ast.literal_eval(sv.loc['IPH', 'ICC_ci'])]
        s['ref_present'] = int((ref > 0).sum()); s['pred_any'] = int((pred > 0).sum())
        R['iph'].append(dict(network=lab, status=status, cohort=cohort, **s))
save_json(R, OUT / 'rev_heldout_volume.json')
rows = []
for kind in ('total', 'iph'):
    for r in R[kind]:
        rows.append(dict(volume='total hemorrhage' if kind == 'total' else 'intraparenchymal', network=r['network'], status=r['status'], cohort=r['cohort'], n=r['n'],
                         ICC=round(r['ICC'], 3), ICC_lo=round(r['ICC_ci'][0], 3), ICC_hi=round(r['ICC_ci'][1], 3), bias_ml=round(r['bias'], 2),
                         LoA_lo_ml=round(r['LoA_lo'], 1), LoA_hi_ml=round(r['LoA_hi'], 1), LoA_width_ml=round(r['LoA_width'], 1),
                         ref_ge30=r['at30']['ref_ge30'], misclassified_30ml=r['at30']['misclassified'], kappa_30ml=round(r['at30']['kappa'], 2),
                         agree_3cat=r['bins_30_80']['agree'], kappa_3cat=round(r['bins_30_80']['kappa'], 2)))
df = pd.DataFrame(rows); df.to_csv(OUT / 'tables/rev_heldout_volume.csv', index=False)
print(df.to_string(index=False))
