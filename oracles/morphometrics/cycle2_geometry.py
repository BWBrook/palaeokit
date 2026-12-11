"""Closed forms and finite enumerations; run from the repository root. No palaeokit imports."""

import hashlib
import itertools
import json
import math
from pathlib import Path


FOLDER = Path(__file__).resolve().parent
cases, edges, readers = [], [], []


def expect(field, value, tol=1e-12):
    return {"path": "r." + field, "value": value, "rtol": tol, "atol": tol,
            "reason": "rounding in elementary functions, linear algebra or exact enumeration"}


def case(op, name, args, values, derivation, target=cases):
    target.append({"id": name, "operation": op, "derivation": derivation,
                   "steps": [{"id": "r", "op": op, "args": args}],
                   "expect": [expect(field, value) for field, value in values.items()]})


def refused(op, name, args, code):
    edges.append({"id": name, "operation": op, "steps": [{"id": "r", "op": op, "args": args}], "raises": code})


shape = [[[2, 2], [2, 4], [0, 2]]]
case("bookstein", "oriented-baseline", {"x": shape}, {"values": [[[0,0],[1,0],[0,1]]]},
     "Rotate the vertical length-two baseline clockwise and divide both axes by its length.")
lengths = [[1,2],[2,4],[4,8]]
for method, values in [
    ("burnaby_isometric", [[0,0]]*3),
    ("burnaby_allometric", [[-math.log(2)/2, math.log(2)/2]]*3),
    ("elliott", [[7/3,14/3]]*3),
]:
    case("remove_size", "size-ray-"+method, {"x": lengths, "method": method}, {"values": values},
         "On the original scale all lengths lie on (1,2). Logs lie on (1,1) plus (0,log 2). Elliott has both slopes one.")
case("multivariate_allometry", "allometric-squares", {"x":[[1,1],[2,4],[4,16],[8,64]]},
     {"pc1_fraction": 1, "coefficients.coefficient":[2/3,4/3]}, "Log points lie along (1,2); divide by the mean loading.")
square = [[0,0],[1,0],[1,1],[0,1]]
stretches = [(5+math.sqrt(5))/2, (5-math.sqrt(5))/2]
case("tps", "affine-strains", {"source":square, "target":[[3+2*x+y,-1+x+3*y] for x,y in square],"grid_size":3},
     {"bending_energy":0, "affine":[[3,-1],[2,1],[1,3]], "area_factor":[5]*4,
      "principal_stretches":[stretches]*4, "principal_strains":[[(s*s-1)/2 for s in stretches]]*4},
     "Symmetric positive map with trace five and determinant five; zero radial coefficients and known stretches.")
case("tps", "single-square-bend", {"source":square, "target":[[0,0],[1,0],[1,2],[0,1]],"points":square},
     {"bending_energy":1/(8*math.log(2)), "warp_energies":[1/(2*math.log(2))], "evaluated":[[0,0],[1,0],[1,2],[0,1]]},
     "The sole non-affine unit vector (1,-1,1,-1)/2 has kernel eigenvalue 2 log 2 for the Bookstein kernel. Its y score has magnitude 1/2.")
def rect(c,s):
    return [[-c/2,-s/2],[c/2,-s/2],[c/2,s/2],[-c/2,s/2]]
rects = [rect(3/5,4/5),rect(math.sqrt(0.5),math.sqrt(0.5)),rect(4/5,3/5)]
slope = [[(b-a)/2 for a,b in zip(l,r)] for l,r in zip(rects[0],rects[-1])]
for align in [True,False]:
    case("shape_regression", "symmetric-rectangles-align-"+str(align), {"x":rects,"covariate":[-1,0,1],"align":align},
         {"slope":slope}, "Three centred unit rectangles are already optimally aligned. The OLS slope is half the endpoint difference.")
for reflect in [True,False]:
    cos_half = math.sqrt((1+24/25)/2)
    case("procrustes", "full-midpoint-reflection-"+str(reflect), {"x":[rects[0],rects[2]],"scaling":"full","reflection":reflect},
         {"scale_factors":[cos_half]*2,"distances.procrustes_distance":[math.sqrt((1-24/25)/2)]*2},
         "The unit preshape dot product is 24/25. Optimal mean bisects their angle; scale=cos(angle/2), distance=sin(angle/2).")
for data_type, data, varsum, rangesum, dis, d, rare_range in [
    ("coordinates", [[0,0],[1,0],[0,1]], 2/3,2,2+math.sqrt(2),2,4/3),
    ("discrete", [[0],[1],[1]],1/3,1,2,1,2/3),
]:
    case("disparity","three-specimens-"+data_type, {"x":data,"data_type":data_type,"rarefy_to":2},
         {"table.sum_variance":[varsum],"table.mean_variance":[varsum/d],"table.sum_range":[rangesum],
          "table.sum_distance":[dis],"table.mean_distance":[dis/3],"rarefied.sum_range":[rare_range]},
         "Coordinate axes and three unordered pairs can be counted directly. The binary character embeds at positions 0,1,1.")
for unit in ["degrees", "radians"]:
    for axial in [False,True]:
        raw = (math.pi / 180 if unit=="radians" else 1) / (2 if axial else 1)
        case("mardia_watson_wheeler","six-ranks-"+unit+str(axial),{"angles":[v*raw for v in range(0,180,30)],
             "groups":["a"]*3+["b"]*3,"unit":unit,"axial":axial},
             {"statistic":16/3,"p_value":math.exp(-8/3)}, "Uniform rank vectors in the two groups have squared lengths four; chi-square(2) tail is exp(-W/2).")
        case("circular_correlation","opposite-sines-"+unit+str(axial),{"x":[v*raw for v in [0,30,60]],
             "y":[v*raw for v in [0,-30,-60]],"unit":unit,"axial":axial},
             {"coefficient":-1,"statistic":-math.sqrt(2),"p_value":math.erfc(1)},
             "Reflected sine deviations are ±1/2 about their respective means; the two-sided normal tail is erfc(1).")
case("circular_summary","constant-direction-kernel-and-bin-test",{"angles":[15]*12,"bins":3,"kde_kappa":0,
     "bootstrap":9,"seed":313},{"kde.density.0":1/360,"uniformity.statistic":24,"uniformity.p_value":math.exp(-12),
     "bootstrap_ci":[15,15]}, "Zero concentration is uniform per degree, all counts enter the first bin, and every resample is identical.")
for fmt in ["trend_plunge","dip_azimuth","strike_dip"]:
    az = [0,90,0,45]
    inc = [0,0,90,45]
    if fmt != "trend_plunge":
        az = [(a - (180 if fmt=="dip_azimuth" else 270)) % 360 for a in az]
        inc = [90-i for i in inc]
    for projection in ["schmidt","wulff"]:
        r = math.sqrt(2)*math.sin(math.pi/8) if projection=="schmidt" else math.tan(math.pi/8)
        f = 2*(1+4/9)
        avg = -math.expm1(-f)/f
        sd = math.sqrt(4 * (-math.expm1(-2*f)/(2*f) - avg**2))
        density = (2*math.exp(-f)+1+math.exp(f*(math.sqrt(0.5)-1))-4*avg)/sd
        case("spherical_summary", "orthogonal-triad-plus-pole-"+fmt+"-"+projection,
             {"bearing":az,"inclination":inc,"format":fmt,"projection":projection,"grid_size":5},
             {"eigenvalues":[0.5,0.25,0.25],"statistic":1.25,"coordinates.east":[0,1,0,r/math.sqrt(2)],
              "coordinates.north":[1,0,0,r/math.sqrt(2)],"density.z.6":density},
             "Scatter=(I+vv')/4 for three orthogonal unit axes and one oblique pole; test stereographic radii and the central kernel.")
case("quadrat_dispersion","all-individuals-in-one-quadrat",{"counts":[12,0,0,0]},
     {"morisita":4,"smith_gill":1,"statistic":36}, "One of four quadrats contains every individual: maximal clumping; Pearson X²=36.")
obs=[0,1,2,3]
pairs=[[(0,1),(1,2),(2,3)],[(0,2),(1,3),(0,3)]]
def morans(z, which):
    z=[v-1.5 for v in z]
    return 4*sum(z[a]*z[b] for a,b in which)/(len(which)*sum(v*v for v in z))
distributions=[[morans(v,p) for v in itertools.permutations(obs)] for p in pairs]
case("moran_correlogram","four-point-exhaustive-randomisation",{"points":[[i,0] for i in obs],"values":obs,"bins":[0,1.1,4]},
     {"table.pairs":[3,3],"table.moran_i":[morans(obs,p) for p in pairs],
      "table.variance":[sum((x+1/3)**2 for x in v)/24 for v in distributions]},
     "Enumerate all 24 permutations of the observed values on the path and its complementary graph.")
case("cla","pythagorean-pair-histogram",{"points":[[0,0],[3,0],[0,4]],"bins":[0,3.5,4.5,5],"simulations":0},
     {"table.count":[1,1,1],"mean_distance":4}, "Each edge of the 3-4-5 triangle falls in a different bin.")
for window in ["bounding_box",[0,5,0,6]]:
    xy = [(0,1),(4,3),(2,0),(3,4),(1,2)]
    w,h=(4,4) if isinstance(window,str) else (5,6)
    distances=[min(math.hypot(x-v+dx*w,y-u+dy*h) for j,(v,u) in enumerate(xy) if i!=j
                   for dx in (-1,0,1) for dy in (-1,0,1)) for i,(x,y) in enumerate(xy)]
    n=len(xy)
    mean=sum(distances)/n
    expected=.5*math.sqrt(w*h/n)
    se=math.sqrt((4-math.pi)*w*h/(4*math.pi))/n
    z=(mean-expected)/se
    for tail,p in [("two_sided",math.erfc(abs(z)/math.sqrt(2))),("clustered",math.erfc(-z/math.sqrt(2))/2),
                   ("regular",math.erfc(z/math.sqrt(2))/2)]:
        case("clark_evans", "nine-tile-torus-"+("box" if isinstance(window,str) else "rectangle")+"-"+tail,
             {"points":xy,"window":window,"correction":"torus","alternative":tail},
             {"nearest_neighbour_distances":distances,"statistic":mean/expected,"p_value":p},
             "Exhaustive search of the nine translated neighbouring copies of all other points.")
case("ripley_k","square-log-slope",{"points":square,"radii":[1,2],"window":[-1,2,-1,2],"correction":"none","simulations":0},
     {"fractal_dimension":math.log(1.5)/math.log(2)}, "Four edges at radius one and six pairs at radius two; log K slope = log(6/4)/log2.")
for kind in ["landmarks","outlines"]:
    for apply in [False,True]:
        fixture = "tests/fixtures/shape/calibrated.tps"
        raw = square if kind=="landmarks" else [[0,0],[2,0],[2,1],[0,1]]
        coords = [[v*(0.25 if apply else 1) for v in p] for p in raw]
        case("read_tps","calibrated-tps-"+kind+str(apply),{"source":{"$file":fixture,"sha256":hashlib.sha256(Path(fixture).read_bytes()).hexdigest()},
             "kind":kind,"apply_scale":apply},{"values":[coords] if kind=="landmarks" else coords},
             "Read labelled square/rectangle and apply supplied calibration, omitting the repeated closing vertex.",readers)
fixture = "tests/fixtures/shape/tetrahedron.tps"
case("read_tps","landmark3-record",{"source":{"$file":fixture,"sha256":hashlib.sha256(Path(fixture).read_bytes()).hexdigest()}},
     {"dimensions":3,"centroid_sizes.centroid_size":[3]}, "LM3 carries a scaled right tetrahedron of centroid size three.",readers)
refused("bookstein","coincident-baseline",{"x":[[[0,0],[0,0],[1,0]]]},"zero_baseline")
refused("remove_size","elliott-constant-standard",{"x":[[1,2],[1,4]],"method":"elliott"},"constant_standard")
refused("multivariate_allometry","log-zero-length",{"x":[[1,0],[2,1]]},"invalid_measurements")
refused("tps","collinear-source",{"source":[[0,0],[1,0],[2,0]],"target":square[:3]},"singular_tps")
refused("shape_regression","flat-size-covariate",{"x":rects,"covariate":[1,1,1]},"constant_covariate")
refused("disparity","no-discrete-variation",{"x":[[1],[1],[1]],"data_type":"discrete"},"zero_dispersion")
refused("mardia_watson_wheeler","no-angular-ranks",{"angles":[0]*4,"groups":["a","a","b","b"]},"degenerate_ranks")
refused("circular_correlation","no-mean-angle",{"x":[0,90,180,270],"y":[10,20,40,50]},"undefined_mean_direction")
refused("spherical_summary","pole-outside-hemisphere",{"bearing":[0,90,180],"inclination":[0,-1,2]},"invalid_inclination")
refused("quadrat_dispersion","one-individual",{"counts":[1,0,0,0]},"insufficient_individuals")
refused("moran_correlogram","constant-attribute",{"points":square,"values":[1,1,1,1]},"zero_dispersion")
refused("cla","duplicate-bin-edge",{"points":square,"bins":[0,0,1]},"invalid_bins")
refused("clark_evans","no-periodic-hull",{"points":square,"window":"convex_hull","correction":"torus"},"torus_needs_rectangle")
reader_edges=[{"id":"outline-requested-from-landmarks","operation":"read_tps",
               "steps":[{"id":"r","op":"read_tps","args":{"source":{"$file":fixture},"kind":"outlines"}}],"raises":"invalid_tps"}]
for path,kind,c in [(FOLDER/"cycle2_geometry.exact.json","exact",cases),(FOLDER/"cycle2_geometry.edge.json","edge",edges),
                    (FOLDER.parent/"data"/"read_tps.exact.json","exact",readers),(FOLDER.parent/"data"/"read_tps.edge.json","edge",reader_edges)]:
    path.write_text(json.dumps({"class":kind,"source":{"kind":"elementary Cartesian geometry, finite permutation enumeration and analytical distributions",
                    "generator":"oracles/morphometrics/cycle2_geometry.py"},"cases":c},indent=1,allow_nan=False)+"\n")
