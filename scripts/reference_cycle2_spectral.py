"""Exact finite Fourier transforms and local wavelet/AR(1) significance from published formulas."""
import math

from reference_cycle2_data import reference, write


def main():
    cases = []
    def check(op, tag, args, fields, note):
        cases.append(reference(op, "spectral-"+tag, args, fields, note=note))
    balanced = [1,-1,-1,1]*2
    check("redfit","balanced-one-tone",{"x":balanced,"rho":0.},
          {"frequency":[0,.125,.25,.375,.5],"power":[0,0,8,0,0],"tau":0,"df":2,
           "ar1":[8/5]*5,"critical":[-math.log(.05)*8/5]*5},
          "The repeated four-point pattern has zero mean and linear trend, with all 8 units of spectral density at 1/4. White noise spreads it over five bins, with chi-square(2)/2 tail -ln(.05).")
    check("fourier_spectrum","dft-parseval",{"x":balanced,"method":"dft"},
          {"power":[0,0,8,0,0],"df":[1,2,2,2,1],"peak_frequency":.25},
          "Fourier orthogonality puts all energy at 1/4. Real Fourier endpoints each have one Gaussian degree of freedom.")
    check("fourier_spectrum","odd-reflection-line-test",{"x":[-3,-2,-1,0,1,2,3],"method":"mtm"},
          {"line_f.0":0},
          "An antisymmetric series has zero harmonic intercept at DC: even tapers have zero data coefficient and odd tapers have zero DC response.")
    check("time_frequency","stft-one-contributor",{"x":[1,0,-1,0]*2,"method":"stft","window":4},
          {"power":[[.25]*3]*3,"frequency":[0,.25,.5]},
          "With a periodic four-point Hann taper the three windows each contain a single signed unit at index 2. Dividing by taper sum 2 gives power 1/4 at every frequency.")
    for family, factor, e_fold, confidence in [
            ("morlet",4*math.pi/(6+math.sqrt(38)),1/math.sqrt(2),1-math.exp(-1)),
            ("paul",4*math.pi/9,math.sqrt(2),1-math.exp(-1)),
            ("dog",2*math.pi/math.sqrt(2.5),1/math.sqrt(2),math.erf(1/math.sqrt(2)))]:
        check("time_frequency","period-four-"+family,{"x":[1,-1]*4,"scales":[4/factor],"wavelet":family,
              "rho":.5,"confidence":confidence},{"period":[4],"ar1":[24/35],"critical":[24/35],
              "coi":[factor*e_fold*d for d in [0,1,2,3,3,2,1,0]]},
              "Torrence-Compo Fourier period 4 gives cos(2pi/4)=0. Sample variance 8/7 times AR(1) background 3/5 gives 24/35; confidence chosen to make chi-square quantile equal its df.")
    write("stratigraphy","spectral","exact",{"kind":"finite transforms and published analytical definitions",
          "generator":"scripts/reference_cycle2_spectral.py"},cases)
    edges = []
    for op,args,code in [
            ("redfit",{"x":[0,1,2,3,4,5,6]},"constant_series"),
            ("redfit",{"x":[1,-1]*5},"unidentifiable_persistence"),
            ("redfit",{"x":balanced,"rho":1},"invalid_persistence"),
            ("redfit",{"x":balanced,"simulations":True},"invalid_permutations"),
            ("fourier_spectrum",{"x":balanced,"t":[0,1,2,3,5,6,7,8]},"uneven_spacing"),
            ("fourier_spectrum",{"x":balanced,"method":"mtm","tapers":4},"invalid_tapers"),
            ("time_frequency",{"x":balanced,"scales":[1,1]},"invalid_scales"),
            ("time_frequency",{"x":balanced,"rho":1},"invalid_persistence"),
            ("time_frequency",{"x":balanced,"method":"stft","wavelet":"paul"},"unsupported_combination")]:
        edges.append(reference(op,"spectral-"+op+"-"+code,args,raises=code))
    write("stratigraphy","spectral","edge",{"kind":"spectral domain refusals",
          "generator":"scripts/reference_cycle2_spectral.py"},edges)


if __name__ == "__main__":
    main()
