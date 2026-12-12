"""Lomb WOSA, Fourier multitapers and scale-resolved wavelet analysis."""

import math
from numbers import Real
from typing import Literal

import numpy as np

from ._data import vector
from ._errors import PalaeoError, guard_bytes, option
from ._permute import check_permutations
from ._registry import operation, used_seed
from ._result import Result
from ._timeseries import _confidence, _require_variation, even_step, series


_BLACKMAN_HARRIS = (.4243801, .4973406, .0782793)


def _forward(x, data, t, name, minimum):
    time, y, info = series(x, data, t, name, minimum=minimum)
    if time[0] > time[-1]:
        time, y = time[::-1], y[::-1]
    _require_variation(y,name)
    return time, y, info


def _ar_spectrum(f, step, rho):
    angle = np.pi*f*step
    denominator = ((1-rho)**2+4*rho*np.sin(angle)**2 if rho>=0 else
                   (1+rho)**2-4*rho*np.cos(angle)**2)
    return (1-rho)*(1+rho)/denominator


def _lag(x):
    v = x-x.mean()
    return float(np.clip(v[:-1] @ v[1:] / (v @ v), -.999999, .999999))


def _linres(time, y):
    centered = time-time.mean()
    return y-y.mean()-centered*(centered@(y-y.mean()))/(centered@centered)


def _segment_persistence(time, y):
    from scipy.optimize import minimize_scalar
    dt = np.diff(time)/np.diff(time).mean()
    def loss(rho):
        r = y[1:]-y[:-1]*np.sign(rho)*np.power(abs(rho),dt)
        return r@r
    fits = [minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol":1e-10}).x
            for bounds in ((-1,0),(0,1))]
    rho = min((*fits,0.,1.),key=loss)
    if not 0 < rho < 1:
        raise PalaeoError("unidentifiable_persistence","A segment has no stationary positive AR(1) least-squares fit",
                          hint="Set rho explicitly to use a prespecified null, including zero for white noise.")
    return (rho*(len(time)-1)+1)/(len(time)-4)


def _lomb_basis(time, freq, window):
    phase = 2*np.pi*np.outer(freq,time-time[0])
    theta = .5*np.arctan2(np.sin(2*phase).sum(axis=1),np.cos(2*phase).sum(axis=1))
    phase -= theta[:,None]
    cos, sin = np.cos(phase),np.sin(phase)
    m = len(time)
    j = (m - 1) * (time - time[0]) / (time[-1] - time[0])
    u = (j + 1) / (m + 1) if window == "hann" else j / m
    if window in ("hann", "hann_dplr"):
        weights = 1 - np.cos(2 * np.pi * u)
    elif window == "welch":
        weights = 1 - (2 * u - 1) ** 2
    elif window == "triangular":
        weights = 1 - np.abs(2 * u - 1)
    elif window == "blackman_harris":
        a, b, c = _BLACKMAN_HARRIS
        weights = a - b * np.cos(2 * np.pi * u) + c * np.cos(4 * np.pi * u)
    else:
        weights = np.ones(m)
    weights *= np.sqrt(len(time)/(weights@weights))
    for basis in (cos,sin):
        length = np.linalg.norm(basis,axis=1)
        live = length > np.sqrt(len(time))*1e-10
        basis[live] /= length[live,None]
        basis[~live] = 0
    # Scargle's one-sided transform counts the real DC coefficient twice. At an
    # exactly grid-aligned Nyquist frequency its missing quadrature is the DC term.
    cos[0] *= np.sqrt(2)
    if np.linalg.norm(sin[-1]) == 0:
        sin[-1] = 1/np.sqrt(len(time))
    return cos*weights, sin*weights


@operation(domain="stratigraphy", summary="REDFIT red noise spectrum for irregular time series by overlapping Lomb periodograms",
           keywords=("red noise spectrum", "redfit","Schulz Mudelsee", "AR1", "WOSA", "uneven sampling"),
           conventions=("age runs from older to younger; intercept and slope removed per approximately 50%-overlapping segment",
                        "REDFIT mean-interval Nyquist grid including DC and Harris effective degrees of freedom. "
                        "The interior Hann samples (j+1)/(m+1); hann_dplr samples j/m, as measured in dplR 1.9.0",
                        "segment AR(1) least squares and finite-sample correction; area-matched theoretical spectrum",
                        "simulations=0 reports the raw spectrum; positive simulations correct sampling-window bias"),
           variants=("window","time_type"), plot="stratigraphy:spectral")
def redfit(x, *, t=None, data=None, segments: int = 1, oversample: int = 1,
           window: Literal["rectangular","hann","hann_dplr","welch","triangular","blackman_harris"] = "rectangular",
           time_type: Literal["time","age"] = "time", rho: float | None = None,
           confidence: float = .95, simulations: int = 0, seed: int | None = None):
    """Estimate the AR(1) time scale, Lomb WOSA spectrum, red-noise null and significance levels.

    The AR regression follows increasing time or decreasing geological age. On an evenly spaced
    segment of size m, the interior Hann evaluates j/(m+1), j=1..m; hann_dplr uses j/m, j=0..m-1.
    Irregular intervals use the corresponding fractional position in elapsed time. Supplying rho
    fixes persistence at one mean sampling interval. Simulation supplies a sampling-window bias
    correction and a Monte Carlo level at each frequency.

    >>> import palaeokit as pk
    >>> pk.redfit([2,1,3,5,2,0,5,4],rho=0.).tau
    0.0
    """
    from scipy.stats import chi2
    option(window, ("rectangular","hann","hann_dplr","welch","triangular","blackman_harris"), "window")
    option(time_type, ("time", "age"), "time_type")
    _confidence(confidence)
    time, y, info = _forward(x,data,t,"redfit",6)
    if time_type == "age":
        time, y = -time[::-1], y[::-1]
    if type(segments) is not int or segments < 1 or type(oversample) is not int or oversample < 1:
        raise PalaeoError("invalid_option","segments and oversample must be positive integers")
    if isinstance(simulations,(bool,np.bool_)) or not isinstance(simulations,(int,np.integer)) or simulations != 0:
        check_permutations(simulations)
    size = round(2*len(y)/(segments+1))
    if size<6:
        raise PalaeoError("insufficient_samples","Each overlapping segment needs at least six samples")
    # Allocate rounding ties from the youngest end, as in REDFIT's age-index convention.
    starts = (len(y)-size-np.floor(np.linspace(0,len(y)-size,segments)+.5).astype(int))[::-1]
    dt = np.diff(time).mean()
    nfreq = size*oversample//2+1
    guard_bytes(8*nfreq*(8*size+2*segments*size+int(simulations)), "Lomb WOSA regressors and simulations")
    freq = np.linspace(0,.5/dt,nfreq)
    bases, residuals = [], []
    for start in starts:
        sl = slice(start,start+size)
        bases.append(_lomb_basis(time[sl],freq,window))
        residuals.append(_linres(time[sl],y[sl]))
    def wosa(parts):
        power = dt/segments*sum((c@v)**2+(s@v)**2 for (c,s),v in zip(bases,parts))
        if window == "rectangular":
            power[0] = 0.
        return power
    raw = wosa(residuals)
    centered = y-y.mean()
    if raw.sum() <= dt*np.finfo(float).eps**2*(centered@centered)*len(y):
        raise PalaeoError("constant_series","Linear detrending left no spectral power")
    if rho is None:
        rho = np.mean([_segment_persistence(time[start:start+size],v) for start,v in zip(starts,residuals)])
        if rho >= 1:
            raise PalaeoError("nonstationary_ar1","Bias-corrected AR(1) persistence is at or above the stationary boundary")
    if isinstance(rho,bool) or not isinstance(rho,Real) or not 0<=rho<1:
        raise PalaeoError("invalid_persistence","rho must be in [0,1)")
    tau = -dt/math.log(rho) if rho else 0.
    null = _ar_spectrum(freq,dt,rho)
    null *= raw.sum()/null.sum()
    # Half-segment overlap integral divided by the full-segment energy of this taper.
    a, b, c = _BLACKMAN_HARRIS
    bh_overlap = (.5*a*a + .25*(c*c-b*b)) / (a*a + .5*(b*b+c*c))
    overlap_correlation = {"rectangular": .5, "hann": 1/6, "hann_dplr": 1/6, "welch": 11/32,
                           "triangular": .25, "blackman_harris": bh_overlap}[window]
    dof = segments/(.5+(1-1/segments)*overlap_correlation**2)
    fields = {"frequency":freq,"raw_power":raw,"power":raw,"ar1":null,"critical":null*chi2.ppf(confidence,dof)/dof,
              "rho":rho,"tau":tau,"df":dof,"segments":segments,"segment_size":size,"confidence":confidence,
              "unit":info["unit"],"time_type":time_type,"window":window}
    if simulations:
        rng = np.random.default_rng(used_seed(seed))
        persistence = np.exp(-np.diff(time)/tau) if tau else np.zeros(len(y)-1)
        innovation = np.sqrt(1-persistence**2)
        simulated = np.empty((simulations,len(freq)))
        for i in range(simulations):
            v = rng.normal(size=len(y))
            for k in range(1,len(v)):
                v[k] = persistence[k-1]*v[k-1]+innovation[k-1]*v[k]
            z = wosa([_linres(time[s:s+size],v[s:s+size]) for s in starts])
            simulated[i] = z*(raw.sum()/z.sum())
        correction = simulated.mean(axis=0)/null
        if window == "rectangular":
            correction[0] = 1.
        fields.update(power=raw/correction, bias=correction,
                      mc_critical=np.quantile(simulated,confidence,axis=0)/correction)
    return Result("redfit",fields,diagnostics=info["notes"],headline=("tau","df"))


def _running_median(values, half_width):
    from bisect import bisect_left, insort
    result = np.empty_like(values)
    window = sorted(values[:half_width])
    for i in range(len(values)):
        if i+half_width < len(values):
            insort(window, values[i+half_width])
        if i > half_width:
            window.pop(bisect_left(window, values[i-half_width-1]))
        mid = len(window)//2
        result[i] = (window[(len(window)-1)//2]+window[mid])/2
    return result


def _adaptive_spectrum(coefficients, concentration, variance_density, dt, *, ml96=False):
    eigenpower = dt*abs(coefficients)**2
    power = eigenpower[:2].mean(axis=0)
    leakage = (1-concentration)*variance_density
    tiny = np.finfo(float).tiny
    response = concentration if ml96 else np.sqrt(concentration)
    for _ in range(100):
        weights = response[:,None]*power/np.maximum(
            concentration[:,None]*power+leakage[:,None],tiny)
        squared = weights**2
        revised = (squared*eigenpower).sum(axis=0)/np.maximum(squared.sum(axis=0),tiny)
        if np.allclose(revised,power,rtol=1e-9,atol=np.finfo(float).eps*power.max()):
            break
        power = revised
    # Effective independent complex estimates under the local white-noise approximation.
    df = 2*squared.sum(axis=0)**2/np.maximum((squared**2).sum(axis=0),tiny)
    return revised, df


def _multitaper(y, dt, frequency, tapers, reshape_level):
    from scipy.optimize import minimize_scalar
    from scipy.signal import find_peaks
    from scipy.signal.windows import dpss
    from scipy.stats import chi2, f as fisher_f

    n = len(y)
    if type(tapers) is not int or tapers not in (3,5) or n <= tapers+1:
        raise PalaeoError("invalid_tapers","Use three or five tapers and more observations than tapers + 1")
    guard_bytes(8*n*(12+8*tapers),"Multitaper eigencoefficients, weights and reshaping")
    sequences, concentration = dpss(n,(tapers+1)/2,Kmax=tapers,return_ratios=True)
    transforms = np.fft.rfft(sequences*y,axis=1)
    power,df = _adaptive_spectrum(transforms,concentration,np.var(y)*dt,dt)

    # Regress the complex eigencoefficients on the tapers' DC responses (Thomson F test).
    response = sequences.sum(axis=1)
    response_ss = response@response
    amplitude = response@transforms/response_ss
    residual = transforms-response[:,None]*amplitude
    line_f = (tapers-1)*response_ss*abs(amplitude)**2/np.maximum((abs(residual)**2).sum(axis=0),
                                                               np.finfo(float).tiny)
    # Full smoothing width f_N/4, truncated at each frequency boundary (ML96 Appendix A2).
    half = max(1,round(n/16))
    interim = _running_median(power,half)
    candidates = find_peaks(line_f)[0]
    significant = (line_f[candidates] > fisher_f.ppf(reshape_level,2,2*tapers-2)) & (
        power[candidates] > interim[candidates]*chi2.ppf(reshape_level,df[candidates])/df[candidates])
    lines = candidates[significant]
    reshaped = power
    if len(lines):
        harmonic = np.zeros(len(frequency),complex)
        harmonic[lines] = n*amplitude[lines]
        continuous = y-np.fft.irfft(harmonic,n=n)
        resid_fft = np.fft.rfft(sequences*continuous,axis=1)
        reshaped,_ = _adaptive_spectrum(resid_fft,concentration,np.var(continuous)*dt,dt)
    smooth = _running_median(reshaped,half)
    def model(rho):
        shape = _ar_spectrum(frequency,dt,rho)
        scale = (shape@smooth)/(shape@shape)
        return scale*shape
    def loss(rho):
        residual = smooth-model(rho)
        return residual@residual
    fitted = minimize_scalar(loss,bounds=(0,1-1e-8),method="bounded",options={"xatol":1e-10})
    rho = min((0.,fitted.x,1-1e-8),key=loss)
    return power, df, rho, model(rho), {
        "line_f":line_f,"harmonic_frequencies":frequency[lines],"reshaped_power":reshaped,
        "median_background":smooth,"median_half_width_bins":half,"tapers":tapers,"reshape_level":reshape_level}


def _ml96(y, dt, tapers, confidence, unit):
    from scipy.optimize import minimize_scalar
    from scipy.signal.windows import dpss
    from scipy.stats import chi2

    n = len(y)
    if type(tapers) is not int or tapers not in (3, 5) or n <= tapers + 1:
        raise PalaeoError("invalid_tapers", "Use three or five tapers and more observations than tapers + 1")
    nfft = 5*n + n % 2
    guard_bytes(8*nfft*(12+8*tapers), "Zero-padded multitaper spectra")
    sequences, concentration = dpss(n, (tapers+1)/2, Kmax=tapers, return_ratios=True)
    transforms = np.fft.rfft(sequences*y, nfft, axis=1)[:, 1:-1]
    frequency = np.fft.rfftfreq(nfft, dt)[1:-1]
    power, _ = _adaptive_spectrum(transforms, concentration, np.var(y)*dt, dt, ml96=True)
    power *= 2
    width = int(round(.2*nfft/2, 1)) | 1
    half = width // 2
    smooth = _running_median(power, half) if half else power.copy()
    if half:
        partially_smoothed = power.copy()
        partially_smoothed[half:-half] = smooth[half:-half]
        for i in range(1, half):
            smooth[i] = np.median(partially_smoothed[:2*i+1])
            smooth[-1-i] = np.median(partially_smoothed[-(2*i+1):])
        for end, near, far in ((0, 1, 2), (-1, -2, -3)):
            smooth[end] = np.median([power[end], smooth[near], 3*smooth[near]-2*smooth[far]])
    scale = float(smooth.mean())
    def loss(rho):
        return np.sum((np.log(smooth) - np.log(scale * _ar_spectrum(frequency, dt, rho)))**2)
    fit = minimize_scalar(loss, bounds=(0, 1), method="bounded", options={"xatol": 1e-10})
    rho = min((0., fit.x), key=loss)
    background = scale*_ar_spectrum(frequency, dt, rho)
    df = 2*tapers
    return Result("fourier_spectrum", {"method": "mtm", "background": "ml96", "frequency": frequency,
                  "power": power, "ar1": background, "rho": rho, "critical": background*chi2.ppf(confidence, df)/df,
                  "df": np.full(len(power), df), "median_background": smooth, "background_scale": scale,
                  "median_half_width_bins": half, "tapers": tapers, "peak_frequency": frequency[power.argmax()],
                  "unit": unit}, headline=("method", "peak_frequency"))


@operation(domain="stratigraphy", summary="Fourier spectrum and adaptive Slepian multitaper power with an AR(1) background",
           keywords=("DFT", "Mann Lees", "multitaper", "MTM", "frequency", "spectral density"), variants=("method","background"),
           unreachable=({"method":"dft","background":"ml96"},),
           conventions=("demean then compute one-sided power density on the Fourier grid, in squared input units per frequency",
                        "MTM uses 3 or 5 DPSS tapers, NW=(K+1)/2, and Thomson adaptive weights",
                        "on-grid harmonic F and power tests at reshape_level precede truncated running medians and a linear-power least-squares AR(1) fit",
                        "chi-square degrees of freedom halve at real-valued Fourier endpoints"),
           plot="stratigraphy:spectral")
def fourier_spectrum(x, *, t=None, data=None, method: Literal["dft","mtm"]="dft", tapers: int = 3,
                     confidence: float = .95, reshape_level: float = .95,
                     background: Literal["reshaped","ml96"] = "reshaped"):
    """Return one-sided power density on a regular grid and pointwise significance against AR(1).

    MTM returns the observed and harmonically reshaped spectra. The robust background uses an
    edge-truncated running median of the latter (full width of one quarter of Nyquist) and a
    two-parameter least-squares red-noise fit. Harmonic frequencies lie on the Fourier grid.
    With background="ml96", MTM follows astrochron's log-power background on the positive interior
    frequencies with fivefold zero padding, unreshaped power and a 20%-Nyquist median window.
    The spectrum and thresholds use one-sided density units in either convention.

    >>> import palaeokit as pk
    >>> pk.fourier_spectrum([1,0,-1,0]*4).peak_frequency
    0.25
    """
    from scipy.stats import chi2
    option(method,("dft","mtm"),"method")
    option(background, ("reshaped","ml96"), "background")
    if background == "ml96" and method != "mtm":
        raise PalaeoError("unsupported_combination", "The Mann–Lees background requires multitaper power")
    _confidence(confidence)
    _confidence(reshape_level,"reshape_level")
    time,y,info = _forward(x,data,t,"fourier_spectrum",4)
    dt = even_step(time,"fourier_spectrum")
    y = y-y.mean()
    if background == "ml96":
        return _ml96(y, dt, tapers, confidence, info["unit"])
    n = len(y)
    f = np.fft.rfftfreq(n,dt)
    fields = {}
    if method=="dft":
        guard_bytes(8*n*12,"Fourier spectrum and significance")
        power = dt*abs(np.fft.rfft(y))**2/n
        rho,df = _lag(y),np.full(len(f),2.)
        background = _ar_spectrum(f,dt,rho)*np.var(y)*dt
    else:
        power,df,rho,background,fields = _multitaper(y,dt,f,tapers,reshape_level)
    factor = np.full(len(f),2.)
    factor[0] = 1
    if n%2==0:
        factor[-1] = 1
    df[factor==1] *= .5
    if method=="mtm":
        fields["reshaped_power"] = factor*fields["reshaped_power"]
        fields["median_background"] = factor*fields["median_background"]
    power,background = factor*power,factor*background
    fields.update(method=method,frequency=f,power=power,ar1=background,rho=rho,
                  critical=background*chi2.ppf(confidence,df)/df,df=df,
                  peak_frequency=f[np.argmax(power[1:])+1],unit=info["unit"])
    return Result("fourier_spectrum",fields,headline=("method","peak_frequency"))


def _mother(w, scale, family, dt):
    from scipy.special import gamma
    k = scale*w
    norm = math.sqrt(2*np.pi*scale/dt)
    if family=="morlet":
        return norm*np.pi**(-.25)*np.exp(-.5*(k-6)**2)*(w>0),4*np.pi/(6+np.sqrt(38)),1/np.sqrt(2),2
    if family=="paul":
        m = 4
        positive = np.maximum(k,0)
        return (norm*2**m/math.sqrt(m*math.factorial(2*m-1))*positive**m*np.exp(-positive),
                4*np.pi/(2*m+1),np.sqrt(2),2)
    m = 2
    return -norm*(1j**m)/np.sqrt(gamma(m+.5))*k**m*np.exp(-.5*k**2),2*np.pi/np.sqrt(m+.5),1/np.sqrt(2),1


@operation(domain="stratigraphy", summary="Time-frequency power with STFT or Torrence–Compo continuous wavelets",
           keywords=("cwt","morlet","paul","dog","wavelet","cone of influence","windowed Fourier","evolutive FFT","bandpass"),
           conventions=("CWT power in squared input units; local AR(1) chi-square significance",
                        "Torrence–Compo zero padding, family-specific Fourier periods and cones, sample-variance AR(1) background"),
           variants=("method","wavelet"), unreachable=({"method":"stft","wavelet":"paul"}, {"method":"stft","wavelet":"dog"}),
           plot="stratigraphy:scalogram")
def time_frequency(x, *, t=None, data=None, method: Literal["cwt","stft"]="cwt",
                   wavelet: Literal["morlet","paul","dog"]="morlet", scales=None,
                   window: int = 16, rho: float | None = None, confidence: float = .95, bandpass: float | None = None):
    """Return power through time, including Fourier-equivalent periods and the cone of influence for CWT.

    A bandpass scale returns a single-scale reconstruction in input units, with unit gain
    at the Fourier-equivalent period of the nearest analysed scale. Input series must be
    evenly spaced. The STFT uses a Hann window with half overlap.

    >>> import palaeokit as pk
    >>> pk.time_frequency([0,1,0,-1]*8, scales=[2,4]).power.shape
    (2, 32)
    """
    from scipy.signal import stft
    from scipy.stats import chi2
    option(method,("cwt","stft"),"method")
    option(wavelet,("morlet","paul","dog"),"wavelet")
    _confidence(confidence)
    time,y,info = _forward(x,data,t,"time_frequency",4)
    dt = even_step(time,"time_frequency")
    if method=="stft":
        if wavelet!="morlet" or scales is not None or bandpass is not None or rho is not None:
            raise PalaeoError("unsupported_combination","Wavelet controls apply only to CWT")
        if type(window) is not int or not 3<=window<=len(y):
            raise PalaeoError("invalid_window","STFT window must fit within the measured series")
        guard_bytes(8*len(y)*8,"Short-time Fourier coefficient and power arrays")
        freq,offset,z = stft(y,fs=1/dt,nperseg=window,noverlap=window//2,boundary=None,padded=False)
        return Result("time_frequency",{"method":method,"time":time[0]+offset,"frequency":freq,"power":abs(z)**2},
                      headline=("method",))
    scales = (2*dt*2**(np.arange(max(1,4*int(np.log2(len(y)/2))+1))/4) if scales is None else vector(scales,"scales"))
    if not len(scales) or min(scales)<=0 or np.any(np.diff(scales)<=0):
        raise PalaeoError("invalid_scales","Wavelet scales must be positive and strictly increasing")
    if rho is None:
        rho = _lag(y)
    if isinstance(rho,bool) or not isinstance(rho,Real) or not -1<rho<1:
        raise PalaeoError("invalid_persistence","AR(1) persistence must be inside (-1,1)")
    n = len(y)
    nfft = 2**(math.floor(math.log2(n)+.4999)+1)
    guard_bytes(8*(5*len(scales)*n+10*nfft),"Continuous wavelet coefficients and power")
    w = 2*np.pi*np.fft.fftfreq(nfft,dt)
    w[nfft//2] = abs(w[nfft//2])
    fft = np.fft.fft(y-y.mean(),nfft)
    coeff = np.empty((len(scales),n),dtype=complex)
    for j,scale in enumerate(scales):
        mother, period_factor, coi_factor, df = _mother(w,scale,wavelet,dt)
        coeff[j] = np.fft.ifft(fft*mother)[:n]
    period = scales*period_factor
    coi = period_factor*coi_factor*dt*np.minimum(np.arange(n),np.arange(n)[::-1])
    background = np.var(y, ddof=1)*_ar_spectrum(1/period,dt,rho)
    fields = {"method":method,"wavelet":wavelet,"time":time,"scales":scales,"period":period,"power":abs(coeff)**2,
              "real":coeff.real,"imaginary":coeff.imag,"coi":coi,"ar1":background,"rho":rho,
              "critical":background*chi2.ppf(confidence,df)/df,"df":df}
    if bandpass is not None:
        if isinstance(bandpass,bool) or not isinstance(bandpass,Real) or not scales[0]<=bandpass<=scales[-1]:
            raise PalaeoError("invalid_scales","The bandpass scale must be within the analysed range")
        j = np.argmin(abs(scales-bandpass))
        angular_frequency = np.array([2 * np.pi / period[j]])
        positive = _mother(angular_frequency, scales[j], wavelet, dt)[0][0]
        negative = _mother(-angular_frequency, scales[j], wavelet, dt)[0][0]
        gain = float(np.real(positive + negative)) / 2
        fields.update(bandpass=coeff[j].real / gain, bandpass_scale=scales[j])
    return Result("time_frequency",fields,headline=("method","wavelet"))
