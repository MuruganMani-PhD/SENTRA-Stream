"""Fig. 10: baseline absorption on a natural battery-decay fault (protocol N tail extraction, Cell 7)."""
import numpy as np, pandas as pd
from figstyle import plt, C, save
from sentra_ref import SentraStream
def tail_frames(raw_path):
    cols = ['date', 'time', 'epoch', 'moteid', 'temperature', 'humidity', 'light', 'voltage']
    raw = pd.read_csv(raw_path, sep=r'\s+', names=cols, on_bad_lines='skip').dropna(); raw['moteid'] = raw['moteid'].astype(int)
    raw = raw[(raw.moteid.between(1, 54)) & (raw.temperature.between(-10, 120)) & (raw.humidity.between(0, 100)) & (raw.light.between(0, 5000)) & (raw.voltage.between(1.0, 3.5))]
    out = []
    for m, gp in raw.groupby('moteid'):
        if len(gp) >= 3000:
            sub = gp.iloc[-3000:].copy(); sub['mote'] = m; sub['step'] = np.arange(3000)
            bf = ((sub.voltage < 2.25) & (sub.temperature > 35.0)).astype(int)
            sf = (sub.temperature.rolling(15, min_periods=15).std().fillna(1.0) < 1e-5).astype(int)
            sub['nf'] = np.maximum(bf, sf); out.append(sub)
    return pd.concat(out, ignore_index=True)
def main(figdir, ibrl_raw=None, **_):
    d = tail_frames(ibrl_raw); per = d.groupby('mote').nf.sum(); m = per.idxmax(); sub = d[d.mote == m]
    f = SentraStream(gate_threshold=0.85, warmup=100).run(sub.temperature.values)
    fig, ax = plt.subplots(3, 1, figsize=(6.8, 4.8), sharex=True); s = sub.step.values; fl = sub.nf.values.astype(bool)
    for a in ax: a.fill_between(s, 0, 1, where=fl, transform=a.get_xaxis_transform(), color='red', alpha=0.12, lw=0)
    ax[0].plot(s, sub.voltage, color=C[2], lw=0.8); ax[0].axhline(2.25, ls='--', color='k', lw=0.6); ax[0].set_ylabel('Voltage (V)')
    ax[1].plot(s, sub.temperature, color=C[1], lw=0.8); ax[1].set_ylabel('Temp. ($^\\circ$C)')
    for k, nm in [(0, '$f^P$ point'), (1, '$f^C$ collective')]: ax[2].plot(s, f[:, k], lw=0.9, color=C[k], label=nm)
    ax[2].set_ylim(0, 1.15); ax[2].set_ylabel('Features'); ax[2].legend(ncol=2, fontsize=7.5, loc='upper right')
    ax[2].set_xlabel(f'Step within the final 3,000 readings of mote {m} (shaded: natural fault)')
    fig.align_ylabels(ax); fig.tight_layout(); save(fig, f'{figdir}/fig10_battery_case.pdf')
    return dict(fault_frames=int(d.nf.sum()), motes=int((per > 0).sum()), case_mote=int(m), case_faults=int(per.max()))
