"""SENTRA-Stream reference kernels shared by all package scripts.

transform_stream_fast  : Numba port of Cell 9 (transform_stream_float32_fast) of
                         SENTRA_Stream_JNCA_Complete.ipynb, generalised to a dtype flag.
inject_balanced_anomalies, build_sentra_matrix : verbatim ports of Cell 4.
"""
import numpy as np, pandas as pd
from numba import njit

@njit(cache=True)
def _kernel32(series, W, L, alpha, eps, gate_th, warmup):
    N = len(series); out = np.zeros((N, 4), dtype=np.float32)
    n = 0; wn = 0; mean = np.float32(0.0); M2 = np.float32(0.0)
    w_buf = np.zeros(W, dtype=np.float32); w_ptr = 0; w_sum = np.float32(0.0)
    prev_x = np.float32(0.0); has_prev = False
    dm = np.float32(0.0); var_d = np.float32(1.0)
    l_buf = np.zeros(L, dtype=np.float32); l_ptr = 0
    Sy = np.float32(0.0); Sky = np.float32(0.0)
    a = np.float32(alpha); e = np.float32(eps); three = np.float32(3.0)
    for t in range(N):
        x = np.float32(series[t])
        std = np.sqrt(max(M2 / np.float32(wn - 1), np.float32(0.0))) if wn > 1 else np.float32(1.0)
        f_p = np.tanh(np.abs((x - mean) / (std + e)) / three)
        mw = n if n < W else W
        w_mean = (w_sum / np.float32(mw)) if mw > 0 else mean
        f_c = np.tanh(np.abs((w_mean - mean) / (std + e)) / three)
        dx = (x - prev_x) if has_prev else np.float32(0.0)
        std_d = np.sqrt(max(var_d, np.float32(0.0)))
        f_t = np.tanh(np.abs(dx / (std_d + e)) / three)
        ml = n if n < L else L
        if ml >= 2:
            Sk = np.float32(ml * (ml - 1) / 2.0); Skk = np.float32(ml * (ml - 1) * (2 * ml - 1) / 6.0)
            beta = (np.float32(ml) * Sky - Sk * Sy) / (np.float32(ml) * Skk - Sk * Sk + e)
        else:
            beta = np.float32(0.0)
        f_ca = np.tanh(np.abs((beta * np.float32(ml)) / (std + e)) / three)
        out[t, 0] = f_p; out[t, 1] = f_c; out[t, 2] = f_t; out[t, 3] = f_ca
        if n < warmup or gate_th < 0.0 or f_p <= gate_th:
            wn += 1; d1 = x - mean; mean += d1 / np.float32(wn); M2 += d1 * (x - mean)
        old_w = w_buf[w_ptr]; w_buf[w_ptr] = x; w_ptr = (w_ptr + 1) % W
        if w_ptr == 0:
            s_tmp = np.float32(0.0)
            for j in range(W): s_tmp += w_buf[j]
            w_sum = s_tmp
        else:
            w_sum = w_sum - old_w + x
        if has_prev:
            dm_p = dm; dm = (np.float32(1.0) - a) * dm_p + a * dx
            var_d = (np.float32(1.0) - a) * var_d + a * (dx - dm) * (dx - dm_p)
        prev_x = x; has_prev = True
        if n >= L:
            y_old = l_buf[l_ptr]; Sy = Sy - y_old + x; Sky = Sky - Sy + x + np.float32(L - 1) * x
        else:
            Sky += np.float32(n) * x; Sy += x
        l_buf[l_ptr] = x; l_ptr = (l_ptr + 1) % L; n += 1
    return out

@njit(cache=True)
def _kernel64(series, W, L, alpha, eps, gate_th, warmup):
    N = len(series); out = np.zeros((N, 4), dtype=np.float64)
    n = 0; wn = 0; mean = 0.0; M2 = 0.0
    w_buf = np.zeros(W); w_ptr = 0; w_sum = 0.0
    prev_x = 0.0; has_prev = False; dm = 0.0; var_d = 1.0
    l_buf = np.zeros(L); l_ptr = 0; Sy = 0.0; Sky = 0.0
    for t in range(N):
        x = float(series[t])
        std = np.sqrt(max(M2 / (wn - 1), 0.0)) if wn > 1 else 1.0
        f_p = np.tanh(abs((x - mean) / (std + eps)) / 3.0)
        mw = n if n < W else W
        w_mean = (w_sum / mw) if mw > 0 else mean
        f_c = np.tanh(abs((w_mean - mean) / (std + eps)) / 3.0)
        dx = (x - prev_x) if has_prev else 0.0
        f_t = np.tanh(abs(dx / (np.sqrt(max(var_d, 0.0)) + eps)) / 3.0)
        ml = n if n < L else L
        if ml >= 2:
            Sk = ml * (ml - 1) / 2.0; Skk = ml * (ml - 1) * (2 * ml - 1) / 6.0
            beta = (ml * Sky - Sk * Sy) / (ml * Skk - Sk * Sk + eps)
        else:
            beta = 0.0
        f_ca = np.tanh(abs((beta * ml) / (std + eps)) / 3.0)
        out[t, 0] = f_p; out[t, 1] = f_c; out[t, 2] = f_t; out[t, 3] = f_ca
        if n < warmup or gate_th < 0.0 or f_p <= gate_th:
            wn += 1; d1 = x - mean; mean += d1 / wn; M2 += d1 * (x - mean)
        old_w = w_buf[w_ptr]; w_buf[w_ptr] = x; w_ptr = (w_ptr + 1) % W
        if w_ptr == 0:
            s_tmp = 0.0
            for j in range(W): s_tmp += w_buf[j]
            w_sum = s_tmp
        else:
            w_sum = w_sum - old_w + x
        if has_prev:
            dm_p = dm; dm = (1.0 - alpha) * dm_p + alpha * dx
            var_d = (1.0 - alpha) * var_d + alpha * (dx - dm) * (dx - dm_p)
        prev_x = x; has_prev = True
        if n >= L:
            y_old = l_buf[l_ptr]; Sy = Sy - y_old + x; Sky = Sky - Sy + x + (L - 1) * x
        else:
            Sky += n * x; Sy += x
        l_buf[l_ptr] = x; l_ptr = (l_ptr + 1) % L; n += 1
    return out


# Variant with exact re-summation of the window-local OLS sums every L steps (proposed fix; not used for any reported result)
@njit(cache=True)
def _kernel32r(series, W, L, alpha, eps, gate_th, warmup, refresh):
    N = len(series); out = np.zeros((N, 4), dtype=np.float32)
    n = 0; wn = 0; mean = np.float32(0.0); M2 = np.float32(0.0)
    w_buf = np.zeros(W, dtype=np.float32); w_ptr = 0; w_sum = np.float32(0.0)
    prev_x = np.float32(0.0); has_prev = False
    dm = np.float32(0.0); var_d = np.float32(1.0)
    l_buf = np.zeros(L, dtype=np.float32); l_ptr = 0
    Sy = np.float32(0.0); Sky = np.float32(0.0)
    a = np.float32(alpha); e = np.float32(eps); three = np.float32(3.0)
    for t in range(N):
        x = np.float32(series[t])
        std = np.sqrt(max(M2 / np.float32(wn - 1), np.float32(0.0))) if wn > 1 else np.float32(1.0)
        f_p = np.tanh(np.abs((x - mean) / (std + e)) / three)
        mw = n if n < W else W
        w_mean = (w_sum / np.float32(mw)) if mw > 0 else mean
        f_c = np.tanh(np.abs((w_mean - mean) / (std + e)) / three)
        dx = (x - prev_x) if has_prev else np.float32(0.0)
        std_d = np.sqrt(max(var_d, np.float32(0.0)))
        f_t = np.tanh(np.abs(dx / (std_d + e)) / three)
        ml = n if n < L else L
        if ml >= 2:
            Sk = np.float32(ml * (ml - 1) / 2.0); Skk = np.float32(ml * (ml - 1) * (2 * ml - 1) / 6.0)
            beta = (np.float32(ml) * Sky - Sk * Sy) / (np.float32(ml) * Skk - Sk * Sk + e)
        else:
            beta = np.float32(0.0)
        f_ca = np.tanh(np.abs((beta * np.float32(ml)) / (std + e)) / three)
        out[t, 0] = f_p; out[t, 1] = f_c; out[t, 2] = f_t; out[t, 3] = f_ca
        if n < warmup or gate_th < 0.0 or f_p <= gate_th:
            wn += 1; d1 = x - mean; mean += d1 / np.float32(wn); M2 += d1 * (x - mean)
        old_w = w_buf[w_ptr]; w_buf[w_ptr] = x; w_ptr = (w_ptr + 1) % W
        if w_ptr == 0:
            s_tmp = np.float32(0.0)
            for j in range(W): s_tmp += w_buf[j]
            w_sum = s_tmp
        else:
            w_sum = w_sum - old_w + x
        if has_prev:
            dm_p = dm; dm = (np.float32(1.0) - a) * dm_p + a * dx
            var_d = (np.float32(1.0) - a) * var_d + a * (dx - dm) * (dx - dm_p)
        prev_x = x; has_prev = True
        if n >= L:
            y_old = l_buf[l_ptr]; Sy = Sy - y_old + x; Sky = Sky - Sy + x + np.float32(L - 1) * x
        else:
            Sky += np.float32(n) * x; Sy += x
        l_buf[l_ptr] = x; l_ptr = (l_ptr + 1) % L; n += 1
        if refresh and n >= L and l_ptr == 0:
            Sy = np.float32(0.0); Sky = np.float32(0.0)
            for j in range(L):
                Sy += l_buf[j]; Sky += np.float32(j) * l_buf[j]
    return out

@njit(cache=True)
def _kernel64r(series, W, L, alpha, eps, gate_th, warmup, refresh):
    N = len(series); out = np.zeros((N, 4), dtype=np.float64)
    n = 0; wn = 0; mean = 0.0; M2 = 0.0
    w_buf = np.zeros(W); w_ptr = 0; w_sum = 0.0
    prev_x = 0.0; has_prev = False; dm = 0.0; var_d = 1.0
    l_buf = np.zeros(L); l_ptr = 0; Sy = 0.0; Sky = 0.0
    for t in range(N):
        x = float(series[t])
        std = np.sqrt(max(M2 / (wn - 1), 0.0)) if wn > 1 else 1.0
        f_p = np.tanh(abs((x - mean) / (std + eps)) / 3.0)
        mw = n if n < W else W
        w_mean = (w_sum / mw) if mw > 0 else mean
        f_c = np.tanh(abs((w_mean - mean) / (std + eps)) / 3.0)
        dx = (x - prev_x) if has_prev else 0.0
        f_t = np.tanh(abs(dx / (np.sqrt(max(var_d, 0.0)) + eps)) / 3.0)
        ml = n if n < L else L
        if ml >= 2:
            Sk = ml * (ml - 1) / 2.0; Skk = ml * (ml - 1) * (2 * ml - 1) / 6.0
            beta = (ml * Sky - Sk * Sy) / (ml * Skk - Sk * Sk + eps)
        else:
            beta = 0.0
        f_ca = np.tanh(abs((beta * ml) / (std + eps)) / 3.0)
        out[t, 0] = f_p; out[t, 1] = f_c; out[t, 2] = f_t; out[t, 3] = f_ca
        if n < warmup or gate_th < 0.0 or f_p <= gate_th:
            wn += 1; d1 = x - mean; mean += d1 / wn; M2 += d1 * (x - mean)
        old_w = w_buf[w_ptr]; w_buf[w_ptr] = x; w_ptr = (w_ptr + 1) % W
        if w_ptr == 0:
            s_tmp = 0.0
            for j in range(W): s_tmp += w_buf[j]
            w_sum = s_tmp
        else:
            w_sum = w_sum - old_w + x
        if has_prev:
            dm_p = dm; dm = (1.0 - alpha) * dm_p + alpha * dx
            var_d = (1.0 - alpha) * var_d + alpha * (dx - dm) * (dx - dm_p)
        prev_x = x; has_prev = True
        if n >= L:
            y_old = l_buf[l_ptr]; Sy = Sy - y_old + x; Sky = Sky - Sy + x + (L - 1) * x
        else:
            Sky += n * x; Sy += x
        l_buf[l_ptr] = x; l_ptr = (l_ptr + 1) % L; n += 1
        if refresh and n >= L and l_ptr == 0:
            Sy = 0.0; Sky = 0.0
            for j in range(L):
                Sy += l_buf[j]; Sky += j * l_buf[j]
    return out


def transform_stream_refresh(series, W=120, L=15, alpha=0.01, eps=1e-6, gate_th=0.85, warmup=100, dtype=np.float32):
    k = _kernel32r if dtype == np.float32 else _kernel64r
    return k(np.ascontiguousarray(series, dtype=np.float64), int(W), int(L), float(alpha), float(eps), float(gate_th), int(warmup), True)

def transform_stream_fast(series, W=120, L=15, alpha=0.01, eps=1e-6, gate_th=0.85, warmup=100, dtype=np.float32):
    """gate_th < 0 disables the Welford gate (equivalent to gate_threshold=None)."""
    k = _kernel32 if dtype == np.float32 else _kernel64
    return k(np.ascontiguousarray(series, dtype=np.float64), int(W), int(L), float(alpha), float(eps), float(gate_th), int(warmup))

def inject_balanced_anomalies(df, seed=42, common_mode_spatial=False):
    rng = np.random.default_rng(seed); df = df.copy(); N = len(df)
    labels = np.zeros(N, dtype=int); atype = np.array(['Normal'] * N, dtype=object)
    motes = sorted(df['mote'].unique())
    for m, grp in df.groupby('mote'):
        idx = grp.index.values; std_t = max(grp['temp'].iloc[:1500].std(), 0.25)
        for s0, s1 in [(200, 1700), (1850, 2900)]:
            pts = rng.choice(np.arange(s0, s1), size=15, replace=False)
            for p in pts:
                df.loc[idx[p], 'temp'] += rng.choice([-1, 1]) * 5.5 * std_t; labels[idx[p]] = 1; atype[idx[p]] = 'Point'
            cs = rng.integers(s0, s1 - 40); df.loc[idx[cs:cs+30], 'temp'] += 2.5 * std_t; labels[idx[cs:cs+30]] = 1; atype[idx[cs:cs+30]] = 'Collective'
            ts = rng.integers(s0, s1 - 20); df.loc[idx[ts:ts+12], 'temp'] += 3.0 * std_t; labels[idx[ts:ts+12]] = 1; atype[idx[ts:ts+12]] = 'Temporal'
            ds = rng.integers(s0, s1 - 50); df.loc[idx[ds:ds+44], 'temp'] += np.linspace(0, 3.0 * std_t, 44); labels[idx[ds:ds+44]] = 1; atype[idx[ds:ds+44]] = 'Drift'
            if m % 8 == 0:
                ss = rng.integers(s0, s1 - 25); df.loc[idx[ss:ss+18], 'temp'] += 3.5 * std_t; labels[idx[ss:ss+18]] = 1; atype[idx[ss:ss+18]] = 'Spatial'
                if common_mode_spatial:
                    for nb in sorted([o for o in motes if o != m], key=lambda x: abs(x - m))[:3]:
                        nb_idx = df[df['mote'] == nb].index.values; df.loc[nb_idx[ss:ss+18], 'temp'] += 3.2 * std_t
    df['label'] = labels; df['atype'] = atype
    return df

def build_sentra_matrix(df, include_spatial=True, gate_threshold=0.85, W=120, L=15, alpha=0.01, warmup=100):
    N = len(df); core = np.zeros((N, 16), dtype=np.float32)
    for m, grp in df.groupby('mote'):
        idx = grp.index.values
        for d, col in enumerate(['temp', 'hum', 'light', 'volt']):
            core[idx, 4*d:4*(d+1)] = transform_stream_fast(grp[col].values, W, L, alpha, 1e-6, gate_threshold, warmup)
    if not include_spatial:
        return core
    motes = sorted(df['mote'].unique())
    piv = df.pivot(index='step', columns='mote', values='temp').shift(1).bfill()
    sp = np.zeros((N, 1), dtype=np.float32)
    for m in motes:
        nbrs = sorted([o for o in motes if o != m], key=lambda x: abs(x - m))[:5]
        nm = piv[nbrs].mean(axis=1).values; ns = piv[nbrs].std(axis=1).values + 1e-6
        idx = df[df['mote'] == m].index.values; xm = df.loc[idx, 'temp'].values
        sp[idx, 0] = np.tanh(np.abs((xm - nm) / ns) / 3.0)
    return np.hstack([core, sp])
