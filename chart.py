"""Chart for the monitor's messages: 1h with the structure, the range and the liquidity levels on top, 5m with the sweep, the entry level and the trade below.
render(pair, m5, D, tr) -> PNG bytes. m5 = the candles the engine got (server clock), D and tr = what the engine returned for them."""
import io
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mtf_engine as M
from struct_v8 import v8

BG, PANEL, GRID, TXT, MUTED = '#131722', '#161b26', '#232a38', '#d7dae0', '#8a93a6'
UP, DOWN, STRUCT, LEVEL, TARGET, TRIG, STOPC = '#2bb3a3', '#f0605d', '#b6a2f2', '#ffab40', '#6fcf73', '#5aa9ff', '#f0605d'
CLS = {'A': ('лоу корекції', 'хай корекції'), 'B': ('зубець корони', 'зубець корони'), 'C': ('рівень імпульсу', 'рівень імпульсу')}
ARROW = {1: '↑', -1: '↓', 0: '?'}
P5 = lambda x: f'{x:.5f}'

def _candles(ax, o, h, l, c, x0=0):
    x = np.arange(len(o)) + x0; up = c >= o
    ax.vlines(x[up], l[up], h[up], color=UP, lw=0.9, zorder=2); ax.vlines(x[~up], l[~up], h[~up], color=DOWN, lw=0.9, zorder=2)
    hgt = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.0015)
    ax.bar(x[up], hgt[up], bottom=np.minimum(o, c)[up], width=0.66, color=PANEL, edgecolor=UP, lw=0.9, zorder=3)       # rising: hollow
    ax.bar(x[~up], hgt[~up], bottom=np.minimum(o, c)[~up], width=0.66, color=DOWN, edgecolor=DOWN, lw=0.9, zorder=3)   # falling: filled

def _style(ax):
    ax.set_facecolor(PANEL); ax.grid(True, color=GRID, lw=0.6); ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for s in ax.spines.values(): s.set_color(GRID)
    ax.yaxis.tick_right(); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.4f'))

def _labels(ax, items, x, ha='right'):
    """price labels at one x, pushed apart so they do not sit on each other. items: (price, text, colour)"""
    if not items: return
    lo, hi = ax.get_ylim(); gap = (hi - lo) * 0.036; ys = []
    for p, t, col in sorted(items, key=lambda q: q[0]):
        y = min(max(p, lo + gap * 0.6), hi - gap * 0.6)
        if ys and y - ys[-1] < gap: y = ys[-1] + gap
        ys.append(y); ax.text(x, y, t, color=col, fontsize=9.5, ha=ha, va='center', zorder=9, bbox=dict(boxstyle='round,pad=0.22', fc=BG, ec=col, lw=0.7, alpha=0.93))

def render(pair, m5, D, tr, n1=110, n5=132):
    L = D['live']; T = pd.DatetimeIndex(m5.t.values); tk = M.to_kyiv(m5.t.values); n = len(m5); d1 = L['d1']
    h1 = M.to_ctx(m5); tH = h1.t.values; nH = len(h1); v8(h1, **M.CFG); life = list(v8.life); ev = list(v8.evD); rngs = list(v8.ranges)
    hd = nH - 1 if (T[-1] + pd.Timedelta(minutes=M.BAR)).floor(M.CTX) != T[-1].floor(M.CTX) else nH - 2          # last complete 1h candle
    side = -d1; ok = d1 != 0 and L['h4'] == d1
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.4, 12.2), dpi=105, gridspec_kw=dict(height_ratios=[1, 1], hspace=0.13)); fig.patch.set_facecolor(BG)
    head = f"{pair}   1h {ARROW[d1]}  4h {ARROW[L['h4']]}   " + (('шукаємо LONG' if d1 > 0 else 'шукаємо SHORT') if ok else 'без угод: тренди не збігаються' if d1 else 'без угод: тренд 1h не визначений')
    fig.text(0.035, 0.972, head, color=TXT, fontsize=15, fontweight='bold', va='center')
    fig.text(0.035, 0.951, f"{M.to_kyiv([L['t']])[0]:%d.%m.%Y %H:%M} Київ · ціна {P5(L['price'])}" + (' · 1h у боковику' if L['rng'] else ''), color=MUTED, fontsize=10.5, va='center')
    # ---------------- 1h: structure, range, levels
    a = max(0, nH - n1); xs = lambda b: b - a; _style(a1)
    _candles(a1, h1.o.values[a:], h1.h.values[a:], h1.l.values[a:], h1.c.values[a:])
    lo, hi = h1.l.values[a:].min(), h1.h.values[a:].max(); extra = [q['level'] for q in L['levels'][:5]] + ([L['target']] if ok and L['target'] is not None else [])
    extra = [p for p in extra if lo - (hi - lo) * 0.6 <= p <= hi + (hi - lo) * 0.6]; lo, hi = min([lo] + extra), max([hi] + extra); pad = (hi - lo) * 0.07
    a1.set_ylim(lo - pad, hi + pad); right = nH - a + 16; a1.set_xlim(-1, right)
    for r in rngs:                                                           # ranges (the box lived 5 swings without a break)
        if r['right'] >= a: a1.add_patch(Rectangle((xs(max(r['left'], a)) - 0.5, r['bottom']), r['right'] - max(r['left'], a) + 1, r['top'] - r['bottom'], fc='#9aa4b8', ec='none', alpha=0.10, zorder=1))
    pts = sorted([r for r in life if r['born'] <= hd and (r['dead'] is None or r['dead'] > hd) and r['b'] >= a - 60], key=lambda r: r['b'])
    if pts:
        a1.plot([xs(r['b']) for r in pts], [r['p'] for r in pts], color=STRUCT, lw=1.4, alpha=0.85, zorder=4)
        a1.scatter([xs(r['b']) for r in pts if r['b'] >= a], [r['p'] for r in pts if r['b'] >= a], s=26, color=PANEL, edgecolor=STRUCT, lw=1.4, zorder=5)
    for kind, dr, p, f, at in ev:
        if at >= a and at <= hd:
            a1.hlines(p, xs(max(f, a)), xs(at), color=STRUCT, lw=0.9, ls=(0, (4, 3)), zorder=4); a1.text(xs(at), p, ' ' + kind, color=STRUCT, fontsize=8, va='bottom' if dr > 0 else 'top', ha='right', zorder=6)
    lab = []
    for nm, q in (('структурний лоу', L['s_low']), ('структурний хай', L['s_high'])):
        if q is None: continue
        b = int(np.searchsorted(tH, np.datetime64(q[1])))
        if lo - pad <= q[0] <= hi + pad: a1.hlines(q[0], max(xs(b), 0), right, color=STRUCT, lw=1.0, ls=(0, (7, 4)), zorder=4); lab.append((q[0], f'{nm} {P5(q[0])}', STRUCT))
    if ok and L['target'] is not None and lo - pad <= L['target'] <= hi + pad:
        a1.hlines(L['target'], 0, right, color=TARGET, lw=1.2, ls=(0, (2, 2)), zorder=4); lab.append((L['target'], f"ціль {P5(L['target'])}", TARGET))
    if ok:
        for q in L['levels'][:5]:
            b = int(np.searchsorted(tH, np.datetime64(q['t'])))
            if not (lo - pad <= q['level'] <= hi + pad): continue
            big = q['depth'] >= 1.5; a1.hlines(q['level'], max(xs(b), 0), right, color=LEVEL, lw=1.8 if big else 1.0, ls='-' if big else (0, (3, 2)), zorder=5)
            lab.append((q['level'], f"{P5(q['level'])}  {CLS[q['cls']][0 if d1 > 0 else 1]}  {abs(q['dist']) / 1e-4:.0f} п", LEVEL))
    a1.hlines(L['price'], nH - a - 1, right, color=MUTED, lw=0.7, zorder=3)
    _labels(a1, lab, right - 0.6)
    tks = [i for i in range(a, nH) if pd.Timestamp(tH[i]).hour == 0]; a1.set_xticks([xs(i) for i in tks]); a1.set_xticklabels([f'{pd.Timestamp(tH[i]):%d.%m}' for i in tks])
    a1.text(0.008, 0.975, '1h · структура, діапазон, рівні ліквідності', transform=a1.transAxes, color=MUTED, fontsize=9.5, va='top')
    # ---------------- 5m: sweep, entry level, trade
    s = max(0, n - n5); x5 = lambda k: k - s; _style(a2)
    o, h, l, c = [m5[q].values.astype(float) for q in 'ohlc']; _candles(a2, o[s:], h[s:], l[s:], c[s:])
    lo5, hi5 = l[s:].min(), h[s:].max(); idea = L['idea'] if ok else None
    trade = next((x for x in reversed(tr) if x['te'] > T[s]), None)                      # the latest trade inside the window
    ex5 = [q['level'] for q in L['levels'][:3]] if ok else []
    if idea: ex5 += [idea['level'], idea['ext']] + ([idea['rf']] if idea['rf'] is not None else [])
    if trade: ex5 += [trade['pe'], trade['sl']]
    ex5 = [p for p in ex5 if lo5 - (hi5 - lo5) * 0.8 <= p <= hi5 + (hi5 - lo5) * 0.8]; lo5, hi5 = min([lo5] + ex5), max([hi5] + ex5); pad5 = (hi5 - lo5) * 0.08
    a2.set_ylim(lo5 - pad5, hi5 + pad5); right5 = n - s + 22; a2.set_xlim(-1, right5)
    run = None                                                                # hours without entries are dimmed
    for k in range(s, n + 1):
        off = k < n and M.session(tk[k] + pd.Timedelta(minutes=M.BAR)) is None
        if off and run is None: run = k
        if not off and run is not None: a2.axvspan(x5(run) - 0.5, x5(k) - 0.5, color='#000000', alpha=0.38, lw=0, zorder=1); run = None
    lab5 = []
    if ok:
        for q in L['levels'][:3]:
            if lo5 - pad5 <= q['level'] <= hi5 + pad5:
                a2.hlines(q['level'], 0, right5, color=LEVEL, lw=1.6 if q['depth'] >= 1.5 else 1.0, ls='-' if q['depth'] >= 1.5 else (0, (3, 2)), zorder=4)
                lab5.append((q['level'], f"{P5(q['level'])}  {CLS[q['cls']][0 if d1 > 0 else 1]}", LEVEL))
    if idea:
        k0 = int(np.searchsorted(T.values, np.datetime64(idea['t0'] - pd.Timedelta(minutes=M.BAR))))
        a2.hlines(idea['level'], max(x5(k0) - 40, 0), x5(k0), color=LEVEL, lw=2.0, zorder=5); a2.scatter([x5(k0)], [idea['level']], marker='x', s=70, color=LEVEL, lw=2.2, zorder=7)
        lab5.append((idea['level'], f"знято {P5(idea['level'])}", LEVEL))
        if idea['rf'] is not None:
            a2.hlines(idea['rf'], max(x5(k0) - 30, 0), right5, color=TRIG, lw=1.5, ls=(0, (5, 3)), zorder=5)
            lab5.append((idea['rf'], f"вхід: закриття 5m {'вище' if d1 > 0 else 'нижче'} {P5(idea['rf'])}", TRIG))
        ku = n + int((idea['until'] - L['t']).total_seconds() // (60 * M.BAR))
        if x5(ku) < right5: a2.axvline(x5(ku), color=TRIG, lw=1.0, ls=':', zorder=4); a2.text(x5(ku), lo5 - pad5 * 0.55, f" до {M.to_kyiv([idea['until']])[0]:%H:%M}", color=TRIG, fontsize=9, va='center')
    if trade:
        ke = int(np.searchsorted(T.values, np.datetime64(trade['te']))); kx = int(np.searchsorted(T.values, np.datetime64(trade['tx']))) if trade['how'] != 'time' else n + 14
        x0, x1 = x5(ke) - 0.5, min(x5(kx), right5 - 1); pe, sl, tp = trade['pe'], trade['sl'], trade['tp']; tpv = min(max(tp, lo5 - pad5), hi5 + pad5)
        a2.add_patch(Rectangle((x0, min(pe, sl)), x1 - x0, abs(pe - sl), fc=STOPC, ec='none', alpha=0.20, zorder=2)); a2.add_patch(Rectangle((x0, min(pe, tpv)), x1 - x0, abs(pe - tpv), fc=TARGET, ec='none', alpha=0.16, zorder=2))
        ks = int(np.searchsorted(T.values, np.datetime64(trade['ts'])))                 # the swept 1h level and the 5m fractal whose break was the entry
        if ks >= s and not idea:
            a2.hlines(trade['level'], max(x5(ks) - 40, 0), x5(ks), color=LEVEL, lw=2.0, zorder=5); a2.scatter([x5(ks)], [trade['level']], marker='x', s=70, color=LEVEL, lw=2.2, zorder=7)
            a2.text(max(x5(ks) - 40, 0), trade['level'], f"знято {P5(trade['level'])} ", color=LEVEL, fontsize=9, ha='right', va='center', zorder=8)
            if trade.get('rf') is not None and trade.get('rf_t') is not None:
                kr = int(np.searchsorted(T.values, np.datetime64(trade['rf_t'])))
                if kr >= s: a2.hlines(trade['rf'], x5(kr), x5(ke), color=TRIG, lw=1.3, ls=(0, (5, 3)), zorder=5); a2.text(x5(kr), trade['rf'], 'злам фрактала ', color=TRIG, fontsize=9, ha='right', va='center', zorder=8)
        a2.hlines(pe, x0, x1, color=TXT, lw=1.3, zorder=6); a2.hlines(sl, x0, x1, color=STOPC, lw=1.3, zorder=6)
        lab5 += [(pe, f"{'LONG' if trade['dir'] > 0 else 'SHORT'} {P5(pe)}", TXT), (sl, f"стоп {P5(sl)}  {trade['risk_pips']:.0f} п", STOPC)]
        if lo5 - pad5 <= tp <= hi5 + pad5: a2.hlines(tp, x0, x1, color=TARGET, lw=1.3, zorder=6); lab5.append((tp, f"ціль {P5(tp)}  {trade['rr']:.1f}R", TARGET))
        else: lab5.append((tpv, f"ціль {P5(tp)}  {trade['rr']:.1f}R  {'↑' if tp > hi5 else '↓'}", TARGET))
    _labels(a2, lab5, right5 - 0.6)
    tks = [k for k in range(s, n) if tk[k].minute == 0 and tk[k].hour % 2 == 0]; a2.set_xticks([x5(k) for k in tks]); a2.set_xticklabels([f'{tk[k]:%H:%M}' for k in tks])
    a2.text(0.008, 0.975, '5m · зняття, рівень входу, угода · затемнено години без входів', transform=a2.transAxes, color=MUTED, fontsize=9.5, va='top')
    fig.subplots_adjust(left=0.035, right=0.925, top=0.93, bottom=0.035)
    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor=BG); plt.close(fig); return buf.getvalue()
