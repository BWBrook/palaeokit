"""Translate selected frozen R outputs into the public palaeokit oracle schema.

Run with no arguments in the B4 workspace, or pass the directory of raw R outputs
(with morphometrics/ and phylogenetics/ subdirectories). To regenerate raw outputs,
copy references/r/oracle_helpers.R and references/r/b4-geometry/*.R to references/r/
in an empty working directory, create oracles/phylogenetics/, and run the four R scripts
there with the locked packages.
The geodesic exact source has a separate mathematical derivation and no R dependency.
"""

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / 'output/b4-harvest/claude-oracles/oracles'
GENERATORS = Path('references/r/b4-geometry')


def mapped(expectations, fields):
    return [dict(item, path=fields[item['path']]) for item in expectations if item['path'] in fields]


def select(case, result):
    return {'id': case['id'], 'steps': copy.deepcopy(case['steps']), 'expect': result}


def read_newick(case):
    raw = {item['path']: item for item in case['expect']}
    tips = raw['t.tips']['value']
    order = sorted(range(len(tips)), key=tips.__getitem__)
    out = select(case, [dict(raw['t.tips'], path='t.tip_labels', value=sorted(tips)), raw['t.rooted']])
    out['ape'] = {name: [[values[i][j] for j in order] for i in order] for name, values in case['ape'].items()}
    return [out]


def phylo(case, op):
    fields = {'r.intercept': 'r.intercept', 'r.slope': 'r.slope', 'r.sigma2': 'r.variance',
              'r.intercept_se': 'r.se_intercept', 'r.slope_se': 'r.se_slope', 'r.slope_test.t': 'r.statistic',
              'r.slope_test.p_value': 'r.p_value', 'r.log_likelihood': 'r.log_likelihood', 'r.lam': 'r.lambda_'}
    if op == 'phylo_rma':
        fields = {'r.intercept': 'r.intercept', 'r.slope': 'r.slope', 'r.means.x': 'r.means.0', 'r.means.y': 'r.means.1'}
    if op == 'pic':
        fields = {'r.contrasts.x': 'r.contrasts.x', 'r.contrasts.y': 'r.contrasts.y',
                  'r.contrasts.x_node': 'r.ancestral_states.x', 'r.contrasts.y_node': 'r.ancestral_states.y',
                  'r.contrasts.variance': 'r.standard_deviations'}
    out = select(case, mapped(case['expect'], fields))
    args = out['steps'][-1]['args']
    traits = {'op': 'measurements', 'id': 'm', 'args': {'x': {'x': args.pop('x'), 'y': args.pop('y')},
                                                      'samples': args.pop('labels')}}
    out['steps'].insert(-1, traits)
    args['traits'] = '@m'
    if 'branch_lengths' in args:
        assert args.pop('branch_lengths') == 'unit'
        args['unit_lengths'] = True
    if 'lam' in args:
        args['lambda_'] = args.pop('lam')
    if op == 'pic':
        for item in out['expect']:
            if item['path'] == 'r.standard_deviations':
                item['value'] = [math.sqrt(v) for v in item['value']]
                item['reason'] = 'ape::pic contrast variances expressed as standard deviations'
    if op == 'pgls':
        for item in case['expect']:
            path = item['path'].replace('residuals', 'residual')
            if path.startswith('r.profile.'):
                assert len(item['value']) == 101
                out['expect'].append(dict(item, path=path.replace('.profile.', '.profiles.'), value=item['value'][::5]))
            if path.startswith('r.profiles.') and path.endswith('.lam'):
                out['expect'].append(dict(item, path='r.lambda_estimates.' + path.split('.')[2]))
    return [out]


def tps(case):
    fields = {'t.bending_energy': 't.bending_energy', 't.warp_eigenvalues': 't.warp_energies',
              't.principal_warps': 't.principal_warps', 't.landmark_strains.expansion': 't.area_factor'}
    raw = {item['path']: item for item in case['expect']}
    out = select(case, mapped(case['expect'], fields))
    for a, b, name in [('t.partial_warps.x', 't.partial_warps.y', 't.partial_scores'),
                       ('t.landmark_strains.major', 't.landmark_strains.minor', 't.principal_stretches')]:
        out['expect'].append(dict(raw[a], path=name, value=list(zip(raw[a]['value'], raw[b]['value']))))
    out['expect'].append(dict(raw['t.linear'], path='t.affine', value=[raw['t.translation']['value'], *raw['t.linear']['value']]))
    args = out['steps'][0]['args']
    xs, ys = zip(*args['source'])
    k = args['grid_size'] = args.pop('grid')
    side = 1.2 * max(max(xs) - min(xs), max(ys) - min(ys))
    gx, gy = [[(min(a) + max(a)) / 2 + side * (i / (k - 1) - 0.5) for i in range(k)] for a in (xs, ys)]
    args['points'] = [[x, y] for y in gy for x in gx]
    out['expect'].append(dict(raw['t.grid_target'], path='t.evaluated', value=sum(raw['t.grid_target']['value'], [])))
    return [out]


def shape(case):
    fields = {'r.percent_predicted': 'r.r_squared', 'r.scores.regression_score': 'r.cac',
              'r.residual_scores': 'r.rsc', 'r.residual_eigenvalues': 'r.rsc_eigenvalues'}
    out = select(case, mapped(case['expect'], fields))
    for item in out['expect']:
        if item['path'] == 'r.r_squared':
            item['value'] /= 100
            item['atol'] /= 100
    args = out['steps'][-1]['args']
    del args['permutations']
    if args['covariate'] == 'log_centroid_size':
        del args['covariate']
    return [out]


def directional(case, op):
    if op == 'mardia_watson_wheeler':
        fields = {s: s for s in ('r.statistic', 'r.df', 'r.p_value')}
        angles = ['angles']
    else:
        fields = {'r.statistic': 'r.coefficient', 'r.z': 'r.statistic', 'r.p_value': 'r.p_value'}
        angles = ['x', 'y']
    out = select(case, mapped(case['expect'], fields))
    out['steps'][0]['args'].pop('kind', None)
    axial = copy.deepcopy(out)
    axial['id'] += '-axial'
    axial['upstream_case'] = case['id']
    args = axial['steps'][0]['args']
    args['axial'] = True
    for name in angles:
        args[name] = [theta / 2 for theta in args[name]]
    return [out, axial]


def spatial(case, op):
    fields = {'r.index': 'r.morisita', 'r.clumped_index': 'r.clumped_limit', 'r.uniform_index': 'r.uniform_limit',
              'r.standardized_index': 'r.smith_gill', 'r.statistic': 'r.statistic', 'r.p_value': 'r.p_value'}
    if op == 'moran_correlogram':
        fields = {'r.table.I': 'r.table.moran_i', 'r.table.variance': 'r.table.variance', 'r.table.pairs': 'r.table.pairs',
                  'r.table.p_value': 'r.table.p_value'}
    out = select(case, mapped(case['expect'], fields))
    args = out['steps'][0]['args']
    args.pop('alternative', None)
    if op == 'moran_correlogram':
        args['bins'] = args.pop('classes')
    return [out]


def disparity(case):
    out = select(case, [dict(item, path='r.table.sum_variance') for item in case['expect'] if 'geomorph' in item['reason']])
    del out['steps'][0]['args']['metric']
    return [out]


JOBS = {
    'read_newick': (read_newick, {'ape-five-rooted', 'ape-u12-rooted', 'ape-unrooted-trifurcation', 'ape-rooted-polytomy-labels'}),
    'pgls': (phylo, {'phylolm-bm-u12', 'caper-pgls-lambda0-t8', 'nlme-gls-pagel-varfixed-lambda0.5-t8',
                     'nlme-ml-lambda-profiles-u12', 'caper-ml-lambda-n12', 'boundary-ml-lambda0-t8',
                     'boundary-ml-lambda1-u12', 'caper-unit-lengths-lambda0', 'caper-unit-lengths-lambda1',
                     'caper-unit-lengths-lambda0.25', 'caper-unit-lengths-ml'}),
    'pic': (phylo, {'ape-pic-eight-tips', 'ape-pic-unit-lengths-topology-only'}),
    'phylo_rma': (phylo, {'phytools-phyl-rma-n12-lambdadefault', 'phytools-phyl-rma-unit-lengths-lambdadefault'}),
    'tps': (tps, {'morpho-shapes-tps-6', 'morpho-shapes-tps-5'}),
    'shape_regression': (shape, {'geomorph-morpho-2d-logcs', 'geomorph-morpho-3d-covariate'}),
    'disparity': (disparity, {'base-sum_variance'}),
    'mardia_watson_wheeler': (directional, {'mww-three-groups-degrees', 'mww-two-groups-radians'}),
    'circular_correlation': (directional, {'cor-circular-circular-degrees', 'cor-circular-circular-radians-weak'}),
    'quadrat_dispersion': (spatial, {'vegan-morisita-clumped-clustered', 'vegan-morisita-mild-clustered', 'vegan-morisita-spaced-clustered'}),
    'moran_correlogram': (spatial, {'ncf-correlog-irregular', 'ncf-correlog-five-classes', 'ape-heptagon-two'}),
}

NOTES = {
    'read_newick': 'ape::read.tree rootedness and tip labels. ape::vcv.phylo and cophenetic.phylo matrices are permuted to sorted labels.',
    'pgls': 'caper, nlme and phylolm fits on the recorded tip IDs. The 21 likelihood ordinates select every fifth point of the 101-point nlme / phytools grid.',
    'pic': 'ape::pic standardized contrasts and contrast standard deviations, ape::ace nodal estimates. The selected trees have alphabetical clade order in both engines.',
    'phylo_rma': 'Brownian phytools::phyl.RMA slope and intercept, with trait means from phytools::phyl.vcv.',
    'tps': 'Morpho::CreateL affine and warp coefficients, Morpho::tps3d evaluations and Jacobians, shapes::bendingenergy eigenvalues. Explicit evaluation points reproduce the R grid extent.',
    'shape_regression': 'shapes::procGPA tangent configurations, geomorph::procD.lm R squared, Morpho::RegScore and CAC residual axes. Percent predicted is expressed as a fraction.',
    'disparity': 'Only geomorph::morphol.disparity group Procrustes variance, converted from divisor n to n-1. Uses the named geomorph row of the source case.',
    'mardia_watson_wheeler': 'circular::watson.wheeler.test, tie-free groups. Its two-group statistic receives the N/(N-1) adjustment to the k-group convention. The axial inputs are half the R angles.',
    'circular_correlation': 'circular::cor.circular(test=TRUE) coefficient, normal statistic and two-sided probability. The axial inputs are half the R angles.',
    'quadrat_dispersion': 'vegan::dispindmorisita clumped, intermediate and even counts with the upper chi-square tail.',
    'moran_correlogram': 'ncf::correlog counts and Moran I on irregular points; ape::Moran.I variance and two-sided normal probability on a regular polygon with equal in-class degrees.',
}


def harvest(raw_dir):
    for op, (adapt, ids) in JOBS.items():
        raw, = raw_dir.glob(f'*/{op}.r.json')
        spec = json.loads(raw.read_text())
        cases = [case for case in spec['cases'] if case['id'] in ids]
        assert {case['id'] for case in cases} == ids
        source = dict(spec['source'], upstream_file=raw.relative_to(raw_dir).as_posix(),
                      upstream_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(), adapter='scripts/harvest_b4_geometry.py')
        source['generator'] = str(GENERATORS / Path(source['generator']).name)
        source['generator_sha256'] = hashlib.sha256((ROOT / source['generator']).read_bytes()).hexdigest()
        source['note'] = NOTES[op]
        out = {'class': 'r', 'operation': op, 'source': source, 'cases': []}
        for case in cases:
            out['cases'].extend(adapt(case, op) if adapt in (phylo, directional, spatial) else adapt(case))
        if op == 'read_newick':
            out['pytest'] = ['tests/test_b4_geometry.py::test_ape_tree_path_matrices']
        path = ROOT / 'oracles' / raw.parent.name / f'b4-{op}.r.json'
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    harvest(Path(sys.argv[1]) if len(sys.argv) > 1 else PACKET)
