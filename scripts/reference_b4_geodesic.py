"""Closed-form, rank-one tangent regression on five points of a shape geodesic."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
angles = [-0.2, -0.1, 0.0, 0.1, 0.2]
scores = [math.sin(a) for a in angles]
covariate = [1.0, 2.0, 2.5, 4.0, 7.0]
centred = [x - sum(covariate) / len(covariate) for x in covariate]
r2 = sum(x * y for x, y in zip(centred, scores))**2 / (sum(x*x for x in centred) * sum(y*y for y in scores))
base = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
shapes = [[[x * (math.cos(a) + math.sin(a)) / math.sqrt(8), y * (math.cos(a) - math.sin(a)) / math.sqrt(8)]
           for x, y in base] for a in angles]
source = {'generator': 'scripts/reference_b4_geodesic.py', 'kind': 'closed form',
          'upstream_file': 'morphometrics/shape_regression.exact.json',
          'upstream_sha256': '0090652ca69060f772e4a425b4fd3e9284104a4aef7270f2ae833def58df362c',
          'derivation': 'Project Z(a)=m cos(a)+u sin(a) at its unit consensus m. The tangent coordinates span u and the CAC scores equal sin(a).'}
case = {'id': 'geodesic-rank-one', 'steps': [{'op': 'landmarks', 'id': 'lm', 'args': {'x': shapes}},
        {'op': 'shape_regression', 'id': 'r', 'args': {'x': '@lm', 'covariate': covariate}}],
        'expect': [{'path': 'r.r_squared', 'value': r2, 'rtol': 1e-10, 'atol': 1e-12,
                    'reason': 'squared correlation of the covariate with sin(a)'},
                   {'path': 'r.cac', 'value': scores, 'rtol': 1e-10, 'atol': 1e-12, 'reason': 'unit slope points along u'},
                   {'path': 'r.rsc_eigenvalues', 'value': [], 'rtol': 0, 'atol': 0, 'reason': 'projection off u leaves no variance'}]}
(ROOT / 'oracles/morphometrics/b4-shape_regression.exact.json').write_text(
    json.dumps({'class': 'exact', 'operation': 'shape_regression', 'source': source, 'cases': [case]}, indent=1) + '\n')
