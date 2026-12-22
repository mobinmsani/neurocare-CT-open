"""Analysis added in revision (post hoc): how far the capacity ratings depend on the rubric thresholds and on the
construct (R1) calls. No rating is changed; the rubric of capacity_rubric_v2.py is re-applied unchanged.

1. Joint threshold grid. Supplementary Table S4 varies one threshold at a time; here every combination of the kappa
   threshold (0.55, 0.60, 0.61, 0.65, 0.70, 0.75), the binary minimum (25, 35, 50), the measurement minimum (50, 100, 200)
   and the threshold coverage (25, 35, 50) is applied (162 combinations, the primary analysis among them).
2. Tipping points. For every endpoint, the threshold values at which its rating would change are derived from the counts and
   kappa values of its references and then confirmed by re-running the rubric at and just beyond those values. Ratings whose
   unmet criteria are categorical (no reference; construct partial; agreement not reported; one annotation per case; no
   reference-negative scan) cannot change under any numeric threshold.
3. Construct calls. The R1 calls of the submission are written out as a matrix of the 17 endpoints by the 11 open resources
   (the unit used for the independent second rating), and each call is moved one level up or down to see whether the
   capacity rating of its endpoint changes; the pairs that were not listed as candidate references (call no) are raised to
   partial in the same way.
"""
import copy, itertools, json
import numpy as np, pandas as pd
import capacity_rubric_v2 as CR
from common import OUT, save_json

EPN = [e[1] for e in CR.EP]
base = {r['endpoint']: r['capacity'] for r in CR.classify()}
assert CR.counts(CR.classify()) == dict(adequate=2, limited=10, none=5)

# ------------------------------------------------------------------ 1. joint grid
KG, BG, CG, TG = (0.55, 0.60, 0.61, 0.65, 0.70, 0.75), (25, 35, 50), (50, 100, 200), (25, 35, 50)
grid = []
for k, b, c, t in itertools.product(KG, BG, CG, TG):
    rr = CR.classify(kmin=k, bmin=b, cmin=c, tmin=t)
    grid.append(dict(kappa=k, binary_min=b, measurement_min=c, threshold_coverage=t, **CR.counts(rr),
                     subtypes_adequate=', '.join([r for r in rr if r['type'] == 'binary_subtype'][0]['subtypes_adequate']),
                     **{r['endpoint']: r['capacity'] for r in rr}))
G = pd.DataFrame(grid); G.to_csv(OUT / 'tables/rev_rubric_joint_grid.csv', index=False)
assert len(G) == 162
prim = G[(G.kappa == 0.61) & (G.binary_min == 35) & (G.measurement_min == 100) & (G.threshold_coverage == 35)].iloc[0]
assert all(prim[e] == base[e] for e in EPN)
per_ep = []
for e in EPN:
    vc = G[e].value_counts().to_dict()
    per_ep.append(dict(endpoint=e, primary=base[e], n_same=int((G[e] == base[e]).sum()), adequate=int(vc.get('adequate', 0)),
                       limited=int(vc.get('limited', 0)), none=int(vc.get('none', 0))))
PE = pd.DataFrame(per_ep); PE.to_csv(OUT / 'tables/rev_rubric_joint_grid_by_endpoint.csv', index=False)
trip = G.groupby(['adequate', 'limited', 'none']).size().reset_index(name='combinations')
changing = PE[PE.n_same < 162].endpoint.tolist()
joint = dict(n_combinations=162, endpoints_never_changing=int((PE.n_same == 162).sum()), endpoints_changing=changing,
             count_triplets=trip.to_dict('records'),
             adequate_range=[int(G.adequate.min()), int(G.adequate.max())], limited_range=[int(G.limited.min()), int(G.limited.max())],
             none_range=[int(G.none.min()), int(G.none.max())],
             by_kappa={str(k): sorted(set(map(tuple, G[G.kappa == k][['adequate', 'limited', 'none']].values.tolist()))) for k in KG},
             subtypes_by_kappa_binary={f'{k}|{b}': sorted(set(G[(G.kappa == k) & (G.binary_min == b)].subtypes_adequate)) for k in KG for b in BG})
# no measurement endpoint (segmentation, total volume, compartment volume, millimeter values, serial change, edema) adequate anywhere
MEAS = [e[1] for e in CR.EP if e[2] in ('segmentation', 'continuous', 'continuous_threshold')]
joint['measurement_endpoints'] = MEAS
joint['measurement_endpoint_adequate_in_any_combination'] = bool((G[MEAS] == 'adequate').any().any())

# ------------------------------------------------------------------ 2. tipping points
K = CR.K


def requirement(etype, r, sub=None):
    """(blockers, req): categorical reasons that no numeric threshold can remove, and, if there are none, the most demanding
    thresholds under which this reference meets every criterion (kappa threshold <= k; binary minimum <= b; measurement
    minimum <= c; threshold coverage <= t)."""
    bl, req = [], {}
    if r['r1'] != 'yes':
        bl.append('R1 construct ' + r['r1'])
    if etype in ('binary', 'binary_subtype', 'side'):
        kap = r['kappa'][sub] if isinstance(r['kappa'], dict) else r['kappa']
        if kap == 'unknown':
            bl.append('R2 reader agreement not reported')
        else:
            req['k'] = min(K[x] for x in kap) if isinstance(kap, tuple) else K[kap]
        if etype == 'side':
            req['b'] = min(r['left'], r['right'])
        else:
            pos = r['pos'][sub] if isinstance(r['pos'], dict) else r['pos']
            neg = r['neg'][sub] if isinstance(r['neg'], dict) else r['neg']
            if pos is None or neg is None:
                bl.append('R3/R4 counts unknown')
            elif neg == 0:
                bl.append('R3 no reference-negative scan')
            else:
                req['b'] = min(pos, neg)
    elif etype == 'segmentation':
        if r['raters'] != 'multi':
            bl.append('R2 one annotation per scan')
        if r['neg'] == 0:
            bl.append('R3 no reference-negative scan')
        else:
            req['b'] = r['neg']
        req['c'] = r['pos']
    else:
        if r['raters'] != 'multi':
            bl.append('R2 one annotation per case')
        nm = r['n_meas'] if isinstance(r['n_meas'], dict) else {'': r['n_meas']}
        req['c'] = min(nm.values())
        if etype == 'continuous_threshold':
            th = r.get('thresholds', 'unknown')
            if th == 'unknown':
                bl.append('R3 coverage of decision thresholds unknown')
            else:
                req['t'] = min(min(t[1], t[2]) for t in th)
                if req['t'] == 0:
                    bl.append('R3 no case beyond a decision threshold')
    return bl, (req if not bl else None)


def cap_of(ep, **kw):
    return {r['endpoint']: r for r in CR.classify(**kw)}[ep]


PRIM = dict(kmin=CR.KAPPA_MIN, bmin=CR.BIN_MIN, cmin=CR.CONT_MIN, tmin=CR.THR_MIN)
NAME = dict(k='kmin', b='bmin', c='cmin', t='tmin')
tips = []
for dom, ep, etype, refs, ev, est in CR.EP:
    cand = [r for r in refs if r['tier'] == 'open']
    row = dict(endpoint=ep, type=etype, primary=base[ep])
    if not cand:
        row.update(depends_on_threshold=False, reason='no open reference measures the endpoint (R1)', condition='none: no numeric threshold enters the rating')
        tips.append(row); continue
    if etype == 'binary_subtype':
        per = {}
        for s in CR.SUBTYPES:
            opts = [(r['name'], requirement(etype, r, s)) for r in cand]
            ok = [(n, q) for n, (b, q) in opts if q is not None]
            per[s] = ok
        assert all(len(v) == 1 and v[0][0] == 'CQ500 reader labels' for v in per.values())   # only CQ500 reports agreement by subtype
        kreq = {s: per[s][0][1]['k'] for s in per}; breq = {s: per[s][0][1]['b'] for s in per}
        k_all, b_all = min(kreq.values()), min(breq.values())
        row.update(depends_on_threshold=True, reference='CQ500 reader labels',
                   reason='adequate only if all five subtypes qualify', k_needed=k_all, b_needed=b_all,
                   detail='; '.join(f'{s}: kappa {kreq[s]:.3f}, {breq[s]} positives' for s in CR.SUBTYPES),
                   condition=f'adequate only with a kappa threshold of {k_all:.3f} or lower and a binary minimum of {b_all} scans or fewer')
        # confirm with the rubric itself
        assert cap_of(ep, kmin=k_all, bmin=b_all)['capacity'] == 'adequate'
        assert cap_of(ep, kmin=k_all + 1e-6, bmin=b_all)['capacity'] == 'limited' and cap_of(ep, kmin=k_all, bmin=b_all + 1)['capacity'] == 'limited'
        row['subtype_thresholds'] = {s: dict(kappa=kreq[s], positives=breq[s]) for s in CR.SUBTYPES}
        tips.append(row); continue
    opts = [(r, *requirement(etype, r)) for r in cand]
    num = [(r, q) for r, b, q in opts if q is not None]
    if not num:
        reasons = sorted({x for r, b, q in opts for x in b})
        row.update(depends_on_threshold=False, reason='; '.join(f"{r['name']}: {', '.join(b)}" for r, b, q in opts),
                   condition='none: every unmet criterion is categorical')
        # confirm: with the most lenient thresholds the rating is still not adequate
        assert cap_of(ep, kmin=-1, bmin=1, cmin=1, tmin=1, pmin=1)['capacity'] == base[ep] != 'adequate'
        tips.append(row); continue
    assert len(num) == 1, (ep, [r['name'] for r, q in num])
    r, q = num[0]
    kw = dict(PRIM); kw.update({NAME[x]: v for x, v in q.items()})
    relaxed = {x: v for x, v in q.items() if (x == 'k' and v < PRIM['kmin']) or (x != 'k' and v < PRIM[NAME[x]])}
    lab = dict(k='kappa threshold', b='binary minimum', c='measurement minimum', t='threshold coverage')
    if base[ep] == 'adequate':
        # margin before adequacy is lost
        assert not relaxed
        row.update(depends_on_threshold=True, reference=r['name'], reason='every criterion met',
                   condition='limited only with ' + ' or '.join(f"a {lab[x]} above {v:.3f}" if x == 'k' else f"a {lab[x]} above {v}" for x, v in q.items()), **{f'{x}_needed': v for x, v in q.items()})
        for x, v in q.items():
            kw2 = dict(PRIM); kw2[NAME[x]] = v
            assert cap_of(ep, **kw2)['capacity'] == 'adequate', (ep, x)
            kw2[NAME[x]] = v + (1e-6 if x == 'k' else 1)
            assert cap_of(ep, **kw2)['capacity'] == 'limited', (ep, x)
    else:
        assert relaxed, ep
        row.update(depends_on_threshold=True, reference=r['name'], reason='; '.join(cap_of(ep)['unmet'].split('; ')),
                   condition='adequate only with ' + ' and '.join(f"a {lab[x]} of {v:.3f} or lower" if x == 'k' else f"a {lab[x]} of {v} or fewer" for x, v in relaxed.items()),
                   **{f'{x}_needed': v for x, v in relaxed.items()})
        kw3 = dict(PRIM); kw3.update({NAME[x]: v for x, v in relaxed.items()})
        assert cap_of(ep, **kw3)['capacity'] == 'adequate', (ep, kw3)
        for x, v in relaxed.items():
            kw4 = dict(kw3); kw4[NAME[x]] = v + (1e-6 if x == 'k' else 1)
            assert cap_of(ep, **kw4)['capacity'] == 'limited', (ep, x)
    tips.append(row)
TP = pd.DataFrame(tips); TP.to_csv(OUT / 'tables/rev_rubric_tipping_points.csv', index=False)
below = TP[TP.primary != 'adequate']
tipping = dict(n_below_adequate=int(len(below)), n_below_adequate_without_numeric_threshold=int((~below.depends_on_threshold).sum()),
               endpoints_without_numeric_threshold=below[~below.depends_on_threshold].endpoint.tolist(),
               endpoints_with_numeric_threshold=below[below.depends_on_threshold].endpoint.tolist(), rows=tips)

# ------------------------------------------------------------------ 3. construct calls by endpoint and open resource
RES = [('A', 'BHSD'), ('B', 'MR-BHSD and training release (MBH-Seg 2025)'), ('C', 'Seg-CQ500'), ('D', 'CQ500'), ('E', 'BHX'), ('F', 'PHE-SICH-CT-IDS'),
       ('G', 'BleedScene3D'), ('H', 'Río Hortega aneurysmal SAH'), ('I', 'TEKNOFEST-2021 stroke'), ('J', 'NeuroVision-CT'), ('K', 'SkullFix')]


def resource_of(name):
    for code, key in (('B', 'MR-BHSD'), ('B', 'MBH-Seg'), ('A', 'BHSD'), ('C', 'Seg-CQ500'), ('D', 'CQ500 reader labels'), ('E', 'BHX'), ('F', 'PHE-SICH'),
                      ('G', 'BleedScene3D'), ('H', 'Río Hortega'), ('I', 'TEKNOFEST'), ('J', 'NeuroVision'), ('K', 'SkullFix')):
        if name.startswith(key):
            return code
    raise KeyError(name)


calls = {}   # (endpoint, resource code) -> authors' R1 call
pairs_ref = 0
for dom, ep, etype, refs, ev, est in CR.EP:
    for r in refs:
        if r['tier'] != 'open':
            continue
        pairs_ref += 1
        key = (ep, resource_of(r['name']))
        assert calls.get(key, r['r1']) == r['r1'], key   # references of one resource never carry different calls for one endpoint
        calls[key] = r['r1']
M = pd.DataFrame([[calls.get((ep, code), 'no') for code, _ in RES] for ep in EPN], index=EPN, columns=[c for c, _ in RES])
M.to_csv(OUT / 'tables/rev_rubric_r1_calls_authors.csv')
n_yes, n_part = int((M == 'yes').sum().sum()), int((M == 'partial').sum().sum())
best = {ep: ('yes' if (M.loc[ep] == 'yes').any() else 'partial' if (M.loc[ep] == 'partial').any() else 'no') for ep in EPN}


def with_calls(change):
    """Capacity ratings after replacing the R1 call of every open reference of (endpoint, resource) pairs in `change`."""
    saved = CR.EP
    new = [(dom, ep, etype, copy.deepcopy(refs), ev, est) for dom, ep, etype, refs, ev, est in saved]   # endpoints sharing a reference list are changed separately
    for dom, ep, etype, refs, ev, est in new:
        for r in refs:
            if r['tier'] == 'open' and (ep, resource_of(r['name'])) in change:
                r['r1'] = change[(ep, resource_of(r['name']))]
    CR.EP = new
    try:
        out = {r['endpoint']: r['capacity'] for r in CR.classify()}
    finally:
        CR.EP = saved
    return out


UP, DOWN = dict(partial='yes'), dict(yes='partial', partial='no')
dec = []
for (ep, code), v in sorted(calls.items(), key=lambda x: (EPN.index(x[0][0]), x[0][1])):
    row = dict(endpoint=ep, resource=code, resource_name=dict(RES)[code], r1=v, capacity=base[ep])
    for lab, mp in (('one_level_up', UP), ('one_level_down', DOWN)):
        if v in mp:
            row[lab] = with_calls({(ep, code): mp[v]})[ep]
        else:
            row[lab] = ''
    row['to_no'] = with_calls({(ep, code): 'no'})[ep]
    row['decisive'] = any(row[x] not in ('', base[ep]) for x in ('one_level_up', 'one_level_down'))
    dec.append(row)
DEC = pd.DataFrame(dec); DEC.to_csv(OUT / 'tables/rev_rubric_r1_decisive.csv', index=False)


def with_partial(ep, code):
    """Capacity rating of an endpoint after raising the call of a pair that was not listed (no) to partial. Such a reference meets R1
    only in part, so it supports a limited rating at most, whatever its readers and counts, which are therefore left open."""
    etype = next(e[2] for e in CR.EP if e[1] == ep)
    extra = dict(binary=dict(kappa='unknown', pos=None, neg=None), binary_subtype=dict(kappa='unknown', pos=None, neg=None),
                 side=dict(kappa='unknown', left=0, right=0), segmentation=dict(raters='unknown', pos=0, neg=0),
                 continuous=dict(raters='unknown', n_meas=0), continuous_threshold=dict(raters='unknown', n_meas=0, thresholds='unknown'))[etype]
    saved = CR.EP
    CR.EP = [(d, e, t_, refs + [CR.ref(dict(RES)[code] + ', partial', 'open', 'any', 'partial', **extra)] if e == ep else refs, ev, est) for d, e, t_, refs, ev, est in saved]
    try:
        out = {r['endpoint']: r['capacity'] for r in CR.classify()}
    finally:
        CR.EP = saved
    assert all(out[e] == base[e] for e in EPN if e != ep)
    return out[ep]


raised = {(ep, code): with_partial(ep, code) for ep in EPN for code, _ in RES if (ep, code) not in calls}
assert len(raised) == 155
raised_changed = [k_ for k_, v in raised.items() if v != base[k_[0]]]
assert all(base[ep] == 'none' and raised[(ep, code)] == 'limited' for ep, code in raised_changed)
all_up = with_calls({k_: 'yes' for k_, v in calls.items() if v == 'partial'})
all_down = with_calls({k_: 'no' for k_, v in calls.items() if v == 'partial'})
cnt = lambda d: {x: sum(1 for v in d.values() if v == x) for x in ('adequate', 'limited', 'none')}
r1 = dict(reference_level_pairs=pairs_ref, resource_level_pairs=len(calls), yes=n_yes, partial=n_part, cells=int(M.size), no_cells=int((M == 'no').sum().sum()),
          best_r1_by_endpoint=best, best_counts={x: sum(1 for v in best.values() if v == x) for x in ('yes', 'partial', 'no')},
          all_partial_to_yes=cnt(all_up), all_partial_to_no=cnt(all_down),
          changed_all_partial_to_no=[e for e in EPN if all_down[e] != base[e]],
          decisive_pairs=DEC[DEC.decisive][['endpoint', 'resource', 'r1', 'one_level_up', 'one_level_down']].to_dict('records'),
          n_decisive=int(DEC.decisive.sum()),
          none_endpoints=[e for e in EPN if base[e] == 'none'], none_cells=int(sum(1 for e in EPN if base[e] == 'none') * len(RES)),
          no_raised_to_partial=dict(pairs=len(raised), capacity_changed=len(raised_changed), changed_to='limited', capacity_unchanged=len(raised) - len(raised_changed),
                                    endpoints_changed=[e for e in EPN if any(k_[0] == e for k_ in raised_changed)]))
save_json(dict(joint_grid=joint, tipping_points=tipping, construct_calls=r1), OUT / 'rev_rubric_robustness.json')
print(json.dumps(joint, indent=1, default=str)[:2600])
print(TP[['endpoint', 'primary', 'depends_on_threshold', 'condition']].to_string(index=False))
print(json.dumps({k_: v for k_, v in r1.items() if k_ != 'best_r1_by_endpoint'}, indent=1))
print(M.to_string())
