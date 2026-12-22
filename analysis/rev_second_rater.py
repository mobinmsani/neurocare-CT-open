"""Analysis added in revision (post hoc): agreement between the authors' construct ratings (R1) and those of an
independent rater, and the capacity ratings that follow from the independent ratings.

Input: the independent ratings (data/second_rating/independent_ratings.csv; 17 endpoints x 11 open resources, Y / P / N), or
the completed rating form itself (xlsx), and the authors' ratings written by rev_rubric_robustness.py
(out/tables/rev_rubric_r1_calls_authors.csv). The table of independent ratings is written from the completed form with
--export; it carries the ratings and comments and, in rater_statements.json, the rater's statements on independence, but
not the name, position or institution of the rater.

Agreement: pairs with identical ratings among all 187 pairs and among the pairs that either rater rated yes or partial;
Cohen's kappa for the three ordered categories, unweighted and with linear weights (ratings one category apart count as
half agreement); percentile bootstrap 95% CIs from 10,000 resamples of the 17 endpoints (the 11 pairs of an endpoint are
kept together). Disagreements are not resolved and the authors' ratings are not changed.

Capacity: the rubric of capacity_rubric_v2.py is re-applied unchanged with the independent rating in place of the
authors' rating for every open reference of the rubric. The authors had listed only candidate references, so a pair that
only the independent rater credits has no record in the rubric. A pair credited in part can support a limited rating at
most. For a pair rated yes, criteria R2-R4 are rated by the same rubric code from the documented readers and case counts of
the resource (DOCUMENTED below; written after the ratings had been returned); a pair rated yes without such a record is
listed under needs_assessment_of_R2_R4 and never decided here.

Robustness: the capacity ratings are also computed with the lower and with the higher of the two ratings of every pair, and
the joint threshold grid of rev_rubric_robustness.py (162 combinations) is repeated with the independent ratings.

Usage: python rev_second_rater.py --ratings ../data/second_rating/independent_ratings.csv [--out results.json]
       python rev_second_rater.py --form /path/to/Second_rater_form_completed.xlsx [--export folder] [--out results.json]
"""
import argparse, copy, csv, datetime, itertools, json, os, sys
import numpy as np, pandas as pd
import openpyxl
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):        # the rubric module prints its tables when imported
    import capacity_rubric_v2 as CR
from common import OUT, save_json

ap = argparse.ArgumentParser()
ap.add_argument('--ratings', help='table of the independent ratings (independent_ratings.csv)')
ap.add_argument('--form', help='the completed rating form (xlsx), in place of --ratings')
ap.add_argument('--export', help='with --form: folder for independent_ratings.csv and rater_statements.json (no name, position or institution)')
ap.add_argument('--out', default=str(OUT / 'rev_second_rater.json'))
ap.add_argument('--resamples', type=int, default=10000)
args = ap.parse_args()
if bool(args.ratings) == bool(args.form) or (args.export and not args.form):
    ap.error('give either --ratings or --form; --export needs --form')

EPN = [e[1] for e in CR.EP]
A = pd.read_csv(OUT / 'tables/rev_rubric_r1_calls_authors.csv', index_col=0)
RES = list(A.columns)
assert list(A.index) == EPN and RES == list('ABCDEFGHIJK') and A.size == 187
LEVEL = dict(no=0, partial=1, yes=2)
CODE = dict(y='yes', yes='yes', p='partial', partial='partial', n='no', no='no')

# ------------------------------------------------------------------ read the independent ratings
STATEMENTS = ('Years of experience in reading head CT',
              'I took no part in designing or carrying out the study (yes / no)',
              'Before completing the form I had not seen the authors’ ratings or the results of their manuscript (yes / no)',
              'I rated without consulting the authors about individual ratings (yes / no)',
              'Date completed')                    # the entries of the form that are kept with the published ratings


def plain(v):
    """Cell value as text or number (dates as ISO dates)."""
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.strftime('%Y-%m-%d')
    return v if isinstance(v, (int, float, bool)) or v is None else str(v).strip()


B = pd.DataFrame(index=EPN, columns=RES, dtype=object)
problems = []
comments = {}
if args.form:
    wb = openpyxl.load_workbook(args.form, data_only=True)
    ws = wb.worksheets[3]
    rows = {}
    head = None
    for row in ws.iter_rows(values_only=True):
        if row[0] == 'No.':
            head = row
        elif head is not None and isinstance(row[0], (int, float, str)) and str(row[0]).strip().isdigit():
            rows[int(str(row[0]).strip())] = row
    assert head is not None and [str(h).split()[0] for h in head[3:14]] == RES, head
    assert sorted(rows) == list(range(1, 18)), sorted(rows)
    for i, ep in enumerate(EPN, 1):
        assert str(rows[i][1]).strip() == ep, (i, rows[i][1], ep)
        for j, code in enumerate(RES):
            v = rows[i][3 + j]
            key = str(v).strip().lower() if v is not None else ''
            if key not in CODE:
                problems.append((ep, code, v))
            else:
                B.loc[ep, code] = CODE[key]
        c = rows[i][14] if len(rows[i]) > 14 else None
        comments[ep] = '' if c is None else ' '.join(str(c).split())
    details = {}
    for row in wb.worksheets[4].iter_rows(values_only=True):
        if row and row[0] and len(row) > 1:
            details[str(row[0]).strip()] = plain(row[1])
    source = os.path.basename(args.form)
else:
    with open(args.ratings, encoding='utf-8', newline='') as f:
        rd = list(csv.DictReader(f))
    assert [r['endpoint'] for r in rd] == EPN, 'the rows of the ratings table are not the 17 endpoints in the order of the rubric'
    for r in rd:
        for code in RES:
            key = str(r.get(code, '')).strip().lower()
            if key not in CODE:
                problems.append((r['endpoint'], code, r.get(code)))
            else:
                B.loc[r['endpoint'], code] = CODE[key]
        comments[r['endpoint']] = r.get('comment', '') or ''
    st = os.path.join(os.path.dirname(os.path.abspath(args.ratings)), 'rater_statements.json')
    details = json.load(open(st, encoding='utf-8')) if os.path.exists(st) else {}
    source = os.path.basename(args.ratings)
if problems:
    print('The ratings are incomplete or have entries other than Y, P or N (%d cells):' % len(problems))
    for p in problems:
        print('   ', p)
    sys.exit(1)
if args.export:
    os.makedirs(args.export, exist_ok=True)
    with open(os.path.join(args.export, 'independent_ratings.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['endpoint'] + RES + ['comment'])
        for ep in EPN:
            w.writerow([ep] + [B.loc[ep, c][0].upper() for c in RES] + [comments[ep]])
    with open(os.path.join(args.export, 'rater_statements.json'), 'w', encoding='utf-8') as f:
        json.dump({k: details.get(k) for k in STATEMENTS}, f, ensure_ascii=False, indent=1)
        f.write('\n')

# ------------------------------------------------------------------ agreement
a = A.values.ravel(); b = B.values.ravel()
ai = np.array([LEVEL[x] for x in a]); bi = np.array([LEVEL[x] for x in b])
ep_of = np.repeat(np.arange(17), 11)


def kappas(x, y):
    """(unweighted, linearly weighted) Cohen's kappa for three ordered categories; None where chance agreement is 1."""
    n = len(x)
    t = np.zeros((3, 3))
    for i, j in zip(x, y):
        t[i, j] += 1
    p = t / n
    r, c = p.sum(1), p.sum(0)
    out = []
    for w in (np.eye(3), 1 - np.abs(np.subtract.outer(np.arange(3), np.arange(3))) / 2.0):
        po, pe = (w * p).sum(), (w * np.outer(r, c)).sum()
        out.append(None if abs(1 - pe) < 1e-12 else float((po - pe) / (1 - pe)))
    return out


k_un, k_w = kappas(ai, bi)
rng = np.random.default_rng(20261217)
boot = []
for _ in range(args.resamples):
    pick = rng.integers(0, 17, 17)
    idx = np.concatenate([np.where(ep_of == e)[0] for e in pick])
    boot.append(kappas(ai[idx], bi[idx]))
bu = np.array([x[0] for x in boot if x[0] is not None]); bw = np.array([x[1] for x in boot if x[1] is not None])
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
table = pd.crosstab(pd.Categorical(a, ['yes', 'partial', 'no']), pd.Categorical(b, ['yes', 'partial', 'no']), dropna=False)
either = (ai > 0) | (bi > 0)
discordant = [dict(endpoint=EPN[k // 11], resource=RES[k % 11], authors=a[k], independent=b[k]) for k in range(187) if a[k] != b[k]]
best = lambda M: {ep: max(M.loc[ep], key=lambda v: LEVEL[v]) for ep in EPN}
best_a, best_b = best(A), best(B)

# ------------------------------------------------------------------ capacity under the independent ratings
def resource_of(name):
    for code, key in (('B', 'MR-BHSD'), ('B', 'MBH-Seg'), ('A', 'BHSD'), ('C', 'Seg-CQ500'), ('D', 'CQ500 reader labels'), ('E', 'BHX'), ('F', 'PHE-SICH'),
                      ('G', 'BleedScene3D'), ('H', 'Río Hortega'), ('I', 'TEKNOFEST'), ('J', 'NeuroVision'), ('K', 'SkullFix')):
        if name.startswith(key):
            return code
    raise KeyError(name)


base = {r['endpoint']: r['capacity'] for r in CR.classify()}
assert CR.counts(CR.classify()) == dict(adequate=2, limited=10, none=5)
listed = set()
for _, ep, _, refs, _, _ in CR.EP:
    for r in refs:
        if r['tier'] == 'open':
            listed.add((ep, resource_of(r['name'])))
            assert r['r1'] == A.loc[ep, resource_of(r['name'])]
assert len(listed) == 32 and all((A.loc[ep, c] != 'no') == ((ep, c) in listed) for ep in EPN for c in RES)

# Documented readers and case counts for the pairs that the independent rater rated yes and the authors had not listed. The counts
# of the mask resources are those of the rubric's own records (segmentation endpoints), and the BHX counts are the scans with a box
# of the given type after linkage to CQ500 (bhx_exact.py). Reader agreement on the derived finding is not reported for any of them:
# not for the BHX boxes of three neuroradiologists, not for boxes derived from the masks of several raters (MR-BHSD, MBH-Seg 2025
# training release), and BHSD, Seg-CQ500, BleedScene3D and Río Hortega carry one annotation per scan. The scans per side were not
# tallied for BleedScene3D; the most favorable case is assumed (every volume counts for both sides).
ICH_, SUB_, LOC_, SIDE_ = EPN[:4]
BXE = json.load(open(OUT / 'bhx_exact.json'))
_seg = {r['name']: r for r in CR.SEG_REFS}
_bx = lambda label: BXE[label]['bhx_scans']


def derived(name, what, **kw):
    r = _seg[name]
    d = dict(kappa='unknown', pos=r['pos'], neg=r['neg'])
    d.update(kw)
    return CR.ref(name + ', ' + what, 'open', r['source'], 'yes', host=r.get('host'), **d)


BHX_ICH = CR.ref('BHX boxes, any box on the scan', 'open', 'CQ500', 'yes', kappa='unknown', pos=_bx('ICH'), neg=BXE['n_scans'] - _bx('ICH'))
BHX_SUB = CR.ref('BHX boxes by subtype', 'open', 'CQ500', 'yes', kappa='unknown', pos={x: _bx(x) for x in CR.SUBTYPES},
                 neg={x: BXE['n_scans'] - _bx(x) for x in CR.SUBTYPES})
DOCUMENTED = {
    (ICH_, 'E'): [BHX_ICH],
    (ICH_, 'G'): [derived('BleedScene3D instance masks (CQ500 volumes)', 'any mask')],
    (ICH_, 'H'): [derived('Río Hortega aneurysmal SAH masks', 'any mask')],
    (SUB_, 'E'): [BHX_SUB],
    (LOC_, 'A'): [derived('BHSD masks', 'boxes derived from masks')],
    (LOC_, 'B'): [derived('MR-BHSD masks (three raters)', 'boxes derived from masks'), derived('MBH-Seg 2025 training masks (two to four raters)', 'boxes derived from masks')],
    (LOC_, 'C'): [derived('Seg-CQ500 masks', 'boxes derived from masks')],
    (LOC_, 'G'): [derived('BleedScene3D instance masks (CQ500 volumes)', 'boxes derived from masks')],
    (LOC_, 'H'): [derived('Río Hortega aneurysmal SAH masks', 'boxes derived from masks')],
    (SIDE_, 'G'): [derived('BleedScene3D instance masks (CQ500 volumes)', 'side derived from masks', left=_seg['BleedScene3D instance masks (CQ500 volumes)']['pos'],
                           right=_seg['BleedScene3D instance masks (CQ500 volumes)']['pos'])],
}
assert not set(DOCUMENTED) & listed


def credited(etype, r1):
    """Record of a credited pair without documented counts. Rated partial it is limited whatever the other criteria (R1 is met only in part)."""
    extra = dict(binary=dict(kappa='unknown', pos=None, neg=None), binary_subtype=dict(kappa='unknown', pos=None, neg=None),
                 side=dict(kappa='unknown', left=0, right=0), segmentation=dict(raters='unknown', pos=0, neg=0),
                 continuous=dict(raters='unknown', n_meas=0), continuous_threshold=dict(raters='unknown', n_meas=0, thresholds='unknown'))[etype]
    return CR.ref('credited pair', 'open', 'any', r1, **extra)


def endpoints_with(M):
    """The endpoints of the rubric with the construct ratings of M (17 x 11): references rated no are left out, and pairs that the
    authors had not listed are added with their documented record."""
    out = []
    for dom, ep, etype, refs, ev, est in CR.EP:
        new = []
        for r in refs:
            if r['tier'] == 'open' and M.loc[ep, resource_of(r['name'])] != 'no':
                new.append(dict(copy.deepcopy(r), r1=M.loc[ep, resource_of(r['name'])]))
        for code in RES:
            v = M.loc[ep, code]
            if (ep, code) not in listed and v != 'no':
                new += [dict(copy.deepcopy(r), r1=v) for r in DOCUMENTED[(ep, code)]] if (v == 'yes' and (ep, code) in DOCUMENTED) else [credited(etype, v)]
        out.append((dom, ep, etype, new, ev, est))
    return out


def capacity_with(M, **thresholds):
    saved = CR.EP
    CR.EP = endpoints_with(M)
    try:
        return {r['endpoint']: r['capacity'] for r in CR.classify(**thresholds)}
    finally:
        CR.EP = saved


assert capacity_with(A) == base
cap = capacity_with(B)
newly = [(ep, code, B.loc[ep, code]) for ep in EPN for code in RES if (ep, code) not in listed and B.loc[ep, code] != 'no']
assert all(A.loc[ep, code] == 'no' for ep, code, _ in newly)
ETYPE = {e[1]: e[2] for e in CR.EP}
needs_assessment, assessed = [], []
for ep, code, v in newly:
    if v != 'yes':
        continue
    if (ep, code) not in DOCUMENTED:
        if cap[ep] != 'adequate':
            needs_assessment.append(dict(endpoint=ep, resource=code, independent=v, question='adequate or limited?'))
        continue
    for r in DOCUMENTED[(ep, code)]:
        subs = CR.SUBTYPES if ETYPE[ep] == 'binary_subtype' else [None]
        rated = {x: CR.rate(ETYPE[ep], r, CR.KAPPA_MIN, CR.BIN_MIN, CR.CONT_MIN, CR.THR_MIN, sub=x) for x in subs}
        assessed.append(dict(endpoint=ep, resource=code, reference=r['name'], rating='adequate' if all(x[0] == 'adequate' for x in rated.values()) else 'limited',
                             unmet=rated[None][1] if None in rated else {x: y[1] for x, y in rated.items()},
                             reference_negative_scans=None if ETYPE[ep] == 'side' else r['neg']))
changed = [dict(endpoint=ep, authors=base[ep], independent=cap[ep]) for ep in EPN if cap[ep] != base[ep]]
cnt = lambda d: {x: sum(1 for v in d.values() if v == x) for x in ('adequate', 'limited', 'none')}

# ------------------------------------------------------------------ pattern of the disagreements
DOMAIN = {e[1]: e[0] for e in CR.EP}
by_domain = []
for dom in dict.fromkeys(DOMAIN.values()):
    m = np.repeat([DOMAIN[e] == dom for e in EPN], 11)
    by_domain.append(dict(domain=dom, pairs=int(m.sum()), identical=int(((a == b) & m).sum()), independent_higher=int(((bi > ai) & m).sum()),
                          independent_lower=int(((bi < ai) & m).sum())))
au = ai > 0
pattern = dict(
    authors_credited=int(au.sum()), of_these_also_credited=int((au & (bi > 0)).sum()), of_these_identical=int((au & (ai == bi)).sum()),
    of_these_lower=int((au & (bi < ai)).sum()), of_these_higher=int((au & (bi > ai)).sum()),
    not_listed=int((~au).sum()), not_listed_rated_no=int((~au & (bi == 0)).sum()), not_listed_rated_partial=int((~au & (bi == 1)).sum()),
    not_listed_rated_yes=int((~au & (bi == 2)).sum()), by_domain=by_domain)
dec = pd.read_csv(OUT / 'tables/rev_rubric_r1_decisive.csv')
dec = dec[dec.decisive.astype(str) == 'True']
decisive = [dict(endpoint=r.endpoint, resource=r.resource, authors=A.loc[r.endpoint, r.resource], independent=B.loc[r.endpoint, r.resource]) for r in dec.itertuples()]

# ------------------------------------------------------------------ robustness of the capacity ratings to the disagreements and to the thresholds
pick = lambda f: pd.DataFrame([[f((A.loc[ep, c], B.loc[ep, c]), key=lambda v: LEVEL[v]) for c in RES] for ep in EPN], index=EPN, columns=RES)
cap_low, cap_high = capacity_with(pick(min)), capacity_with(pick(max))
KG, BG, CG, TG = (0.55, 0.60, 0.61, 0.65, 0.70, 0.75), (25, 35, 50), (50, 100, 200), (25, 35, 50)
MEAS = [e[1] for e in CR.EP if e[2] in ('segmentation', 'continuous', 'continuous_threshold')]
rows = [dict(kappa=k, **capacity_with(B, kmin=k, bmin=x, cmin=y, tmin=z)) for k, x, y, z in itertools.product(KG, BG, CG, TG)]
trip = {}
for r in rows:
    t3 = tuple(sum(1 for ep in EPN if r[ep] == x) for x in ('adequate', 'limited', 'none'))
    trip.setdefault(t3, []).append(r['kappa'])
grid = dict(n_combinations=len(rows), endpoints_never_changing=int(sum(all(r[ep] == cap[ep] for r in rows) for ep in EPN)),
            endpoints_changing=[ep for ep in EPN if any(r[ep] != cap[ep] for r in rows)],
            count_triplets=[dict(adequate=k[0], limited=k[1], none=k[2], combinations=len(v), kappa_thresholds=sorted(set(v))) for k, v in sorted(trip.items())],
            measurement_endpoints=MEAS, measurement_endpoint_adequate_in_any_combination=any(r[ep] == 'adequate' for r in rows for ep in MEAS))

res = dict(
    form=source, rater_details=details, cells=187,
    authors_counts={x: int((a == x).sum()) for x in ('yes', 'partial', 'no')}, independent_counts={x: int((b == x).sum()) for x in ('yes', 'partial', 'no')},
    identical=int((a == b).sum()), identical_share=float((a == b).mean()),
    kappa_unweighted=k_un, kappa_unweighted_ci=ci(bu) if len(bu) else None, kappa_linear=k_w, kappa_linear_ci=ci(bw) if len(bw) else None,
    bootstrap=dict(unit='endpoint (17 clusters of 11 pairs)', resamples=args.resamples, seed=20261217, undefined=int(args.resamples - len(bu))),
    crosstab_authors_rows_independent_columns=table.values.tolist(),
    credited_by_either=int(either.sum()), identical_among_credited=int(((a == b) & either).sum()),
    discordant=discordant, one_category_apart=int((np.abs(ai - bi) == 1).sum()), two_categories_apart=int((np.abs(ai - bi) == 2).sum()),
    best_rating_identical=int(sum(best_a[e] == best_b[e] for e in EPN)),
    ratings={ep: {c: B.loc[ep, c] for c in RES} for ep in EPN},
    capacity=cap, capacity_counts=cnt(cap), capacity_unchanged=int(sum(cap[e] == base[e] for e in EPN)), capacity_changed=changed,
    newly_credited_pairs=[dict(endpoint=ep, resource=code, independent=v) for ep, code, v in newly],
    needs_assessment_of_R2_R4=needs_assessment, newly_credited_yes_assessed=assessed,
    all_capacity_ratings_derived=len(needs_assessment) == 0,
    pattern=pattern, decisive_pairs=decisive,
    capacity_counts_lower_rating=cnt(cap_low), capacity_counts_higher_rating=cnt(cap_high), joint_grid=grid)
save_json(res, args.out)
print(json.dumps({k: v for k, v in res.items() if k not in ('ratings', 'capacity')}, indent=1, default=str, ensure_ascii=False))
if needs_assessment:
    print('\nNOTE: %d pair(s) that the authors had not listed were rated yes by the independent rater, could raise a capacity rating and have no '
          'documented record in this script. Add their readers and case counts to DOCUMENTED; until then these pairs count as limited.' % len(needs_assessment))
