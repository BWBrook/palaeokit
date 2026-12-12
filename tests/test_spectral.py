"""Spectral invariants, reproducible surrogate tests and replay."""

import numpy as np
import pytest

import palaeokit as pk
from palaeokit._spectral import _lomb_basis


def test_redfit_blackman_harris_df_uses_the_power_taper():
    t = np.arange(128.)
    result = pk.redfit(np.sin(t / 4), t=t, window="blackman_harris", segments=3, rho=.3)
    size = result.segment_size
    # At zero frequency the cosine basis is constant before tapering.
    cos, _ = _lomb_basis(t[:size], np.array([0.]), "blackman_harris")
    taper = cos[0]
    overlap = (taper[:size // 2] @ taper[size // 2:]) / (taper @ taper)
    assert result.df == pytest.approx(3 / (.5 + (1 - 1 / 3) * overlap**2), rel=1e-13)


def test_redfit_surrogates_record_seed_and_replay(tmp_path):
    t = np.cumsum([.7,1.1,.9,1.3]*14)
    y = np.sin(t*.8)+.29*np.cos(t*2.1)
    args = dict(t=t,segments=2,rho=.57,window="hann",simulations=79)
    a = pk.redfit(y,**args,seed=103)
    b = pk.redfit(y,**args,seed=103)
    c = pk.redfit(y,**args,seed=104)
    np.testing.assert_array_equal(a.mc_critical,b.mc_critical)
    assert np.any(a.mc_critical != c.mc_critical)
    np.testing.assert_allclose(a.power*a.bias,a.raw_power,rtol=2e-15)
    assert a.record.rng["seed"]==103
    a.save(tmp_path/"seeded")
    assert pk.replay(tmp_path/"seeded").ok
    automatic = pk.redfit(y,**args)
    automatic.save(tmp_path/"automatic")
    assert automatic.record.rng["seed_drawn"] and pk.replay(tmp_path/"automatic").ok
    plain = pk.redfit(y,t=t,segments=2,rho=.57)
    assert plain.record.rng is None
    assert np.isfinite(pk.redfit(y,t=t,rho=0.,simulations=4,seed=1).power).all()


def test_irregular_redfit_time_origin_orientation_and_offset():
    t = np.cumsum([1.,1.5,1.,.5]*16)
    y = np.asarray([0,1,2,1,0,-1,-2,-1]*8)
    base = pk.redfit(y,t=t,segments=3,window="hann")
    transformed = pk.redfit((y+10**9)[::-1],t=(t-50)[::-1],segments=3,window="hann")
    np.testing.assert_allclose(base.power,transformed.power,atol=1e-11)
    assert transformed.tau == pytest.approx(base.tau,rel=1e-7)


@pytest.mark.parametrize("method",["dft","mtm"])
def test_density_and_frequency_time_units(method):
    n = 43
    y = np.random.default_rng(39).normal(size=n)
    a = pk.fourier_spectrum(y,t=np.arange(n),method=method)
    b = pk.fourier_spectrum(y,t=np.arange(n)/4,method=method)
    np.testing.assert_allclose(a.frequency*4,b.frequency)
    np.testing.assert_allclose(a.power/4,b.power)
    np.testing.assert_allclose(a.ar1/4,b.ar1,rtol=1e-7)
    if method=="dft":
        assert a.power.sum()/n == pytest.approx(y.var(),rel=1e-13)


@pytest.mark.parametrize("method",["redfit","mtm","cwt","stft"])
def test_spectral_allocation_guard(method):
    y = [1,0,-1,0]*32
    before = pk.limits()
    try:
        pk.limits(matrix_bytes=64)
        with pytest.raises(pk.PalaeoError) as exc:
            if method=="redfit":
                pk.redfit(y,rho=.1)
            elif method=="mtm":
                pk.fourier_spectrum(y,method=method)
            else:
                pk.time_frequency(y,method=method)
        assert exc.value.code == "resource_limit"
    finally:
        pk.limits(**before)
