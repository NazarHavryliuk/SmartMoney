"""Rules of the four systems (gold day 3R, gold near the record high 5R, gold night 8R, GER40 3R), without any network or Telegram code.
All functions look only at closed candles, except the touch of a daily level, which is an order at a known price and may use the forming candle.
Clock: t = open time in the server clock (New York + 7 h), mk = minute of the Kyiv day at the CLOSE of the candle."""
import numpy as np, pandas as pd
import mtf_engine as M

TS = lambda v: np.datetime64(pd.Timestamp(v).to_datetime64(), 'ns')
ATH0 = 5597.0                                    # record high of gold known when this file was written; a higher price in the data replaces it
SPREAD = dict(XAU=.65, GER=2.5)                   # the spread of the account; changed with /spread. Candles are bid prices, a purchase pays the spread
RR = dict(day=3, ath=5, ngt=8, ger=3)
MIN5 = np.timedelta64(5, 'm'); H = np.timedelta64(1, 'h')

def bars(d, tf):
    """aggregate by the server clock; e = index of the last source candle of the bar"""
    k = d.t.dt.floor(tf).values; n = len(k); w = np.r_[np.where(k[1:] != k[:-1])[0], n - 1]; s = np.r_[0, w[:-1] + 1]
    return dict(t=k[s], s=s, e=w, o=d.o.values[s], h=np.maximum.reduceat(d.h.values, s), l=np.minimum.reduceat(d.l.values, s), c=d.c.values[w])

def frac(v):
    """centre of a 2+2 fractal high"""
    if len(v) < 5: return np.zeros(0, int)
    return np.where((v[2:-2] > v[1:-3]) & (v[2:-2] > v[:-4]) & (v[2:-2] >= v[3:-1]) & (v[2:-2] >= v[4:]))[0] + 2

def clock(d, step):
    k = M.to_kyiv(d.t.values) + pd.Timedelta(minutes=step)
    return np.asarray(k.hour * 60 + k.minute), np.asarray(k.normalize().values).astype('datetime64[ns]')

def day_range(d, step, need):
    """range of the Kyiv day 01:00-22:00, full days only"""
    mk, dk = clock(d, step); w = (mk > 60) & (mk <= 1320)
    g = pd.DataFrame(dict(d=dk[w], h=d.h.values[w], l=d.l.values[w])).groupby('d').agg(h=('h', 'max'), l=('l', 'min'), n=('h', 'size'))
    g = g[g.n > need]; return g.h - g.l

class Ctx:
    """m5: candles t,o,h,l,c (the last one may still be forming: closed=False). h1: long hourly history (gold). m1: minutes of the last day (night)"""
    def __init__(s, m5, h1=None, closed=True, m1=None):
        s.all = m5.reset_index(drop=True); s.d = s.all if closed else s.all.iloc[:-1].reset_index(drop=True); d = s.d
        s.n = len(d); s.t = d.t.values.astype('datetime64[ns]'); s.o, s.h, s.l, s.c = [d[x].values.astype(float) for x in 'ohlc']
        s.mk, s.dk = clock(d, 5); s.mix = s.all; r = day_range(d, 5, 140)
        if h1 is not None and len(h1):
            old = h1[h1.t < s.all.t.iloc[0].floor('1D')]; r0 = day_range(old, 60, 11)
            r = pd.concat([r0[~r0.index.isin(r.index)], r]).sort_index(); s.mix = pd.concat([old[['t', 'o', 'h', 'l', 'c']], s.all[s.all.t >= s.all.t.iloc[0].floor('1D')][['t', 'o', 'h', 'l', 'c']]], ignore_index=True)
        i = np.searchsorted(r.index.values.astype('datetime64[ns]'), s.dk) - 1; a = r.rolling(20).mean().values; v = (r.rolling(20).mean() / r.rolling(120).mean()).values
        s.A = np.where(i >= 0, a[np.maximum(i, 0)], np.nan); s.vr = np.where(i >= 0, v[np.maximum(i, 0)], np.nan); s.m1 = m1
        ny = (M.to_utc(d.t.values) + pd.Timedelta(minutes=5)).tz_convert('America/New_York'); q = np.asarray(ny.hour * 60 + ny.minute)
        s.news = ((q >= 495) & (q <= 525)) | ((q >= 585) & (q <= 615)) | ((q >= 825) & (q <= 870) & (np.asarray(ny.dayofweek) == 2))
        s.price = float(s.all.c.iloc[-1])
    def lag(s, k): return np.r_[np.full(k, np.nan), s.c[:-k]] if s.n > k else np.full(s.n, np.nan)

def levels(d, tf):
    """fractals of the timeframe: side, price, time of the candle, moment it became known, moment of the first touch (NaT = still untouched)"""
    b = bars(d, tf); t = d.t.values.astype('datetime64[ns]'); out = []; hi, lo = d.h.values, d.l.values
    for u, v in ((1, b['h']), (-1, -b['l'])):
        for i in frac(v):
            if i + 3 >= len(v): continue
            k = b['s'][i + 3]; x = (hi[k:] >= v[i]) if u > 0 else (lo[k:] <= -v[i]); j = int(np.argmax(x)) if x.any() else -1
            out.append((u, u * v[i], b['t'][i], t[k], t[k + j] if j >= 0 else np.datetime64('NaT'), k + j if j >= 0 else -1))
    return pd.DataFrame(out, columns=['u', 'L', 't', 'known', 'touch', 'j'])

def in_day_window(m): return (180 <= m < 300) or (600 <= m <= 835) or (900 <= m <= 1200)

# ---------------------------------------------------------------- gold, day
def day(x, since):
    """-> (entries, touches of daily levels, untouched levels)"""
    F = levels(x.mix, '1D'); t5 = x.all.t.values.astype('datetime64[ns]'); mka, dka = clock(x.all, 5); ca = x.all.c.values; out = []; T = []
    for r in F[F.j >= 0].sort_values('j').itertuples():
        if TS(r.touch) < t5[0] or r.j == 0: continue
        i = int(np.searchsorted(t5, TS(r.touch))); pc = ca[i - 1] if i else np.nan
        if r.u * (r.L - pc) <= 0: continue
        T.append((i, r.u, r.L, TS(r.t)))
    T.sort(key=lambda q: (q[0], q[1] * q[2])); seen = set(); K = []
    for q in T:                                                        # the first touch of the day on each side
        g = (dka[q[0]], q[1])
        if g not in seen: seen.add(g); K.append(q)
    c3 = np.r_[np.full(828, np.nan), ca[:-828]] if len(ca) > 828 else np.full(len(ca), np.nan)
    Af = np.r_[x.A, np.full(len(ca) - x.n, x.A[-1])]
    for i, u, L, lt in K:
        A = Af[i]; m = mka[i] - 5
        if t5[i] < since or not in_day_window(m) or m in (835,) or not np.isfinite(A): continue
        out.append(dict(sys='day', far=u * (ca[i - 1] - c3[i - 1]) / A >= 1.5, day=dka[i], typ='A', t=t5[i], u=u, E=L, d=.2 * A, A=A, lv=L, lt=lt, why=f"взято денний фрактал {lt.astype('datetime64[D]').astype(object):%d.%m}"))
    # break of the Asia range after a daily fractal
    g = pd.DataFrame(dict(d=x.dk, h=x.h, l=x.l))[(x.mk > 120) & (x.mk <= 600)].groupby('d').agg(h=('h', 'max'), l=('l', 'min')); U, D = [g[z].reindex(x.dk).values for z in 'hl']; ok = x.mk > 600; pc = np.r_[x.c[0], x.c[:-1]]
    s = np.where(ok & (x.c > U) & (pc <= U), 1, np.where(ok & (x.c < D) & (pc >= D), -1, 0)); ti = np.array([q[0] for q in K], int)
    last = -99
    for i in np.where((s != 0) & (x.t >= since))[0]:
        j = np.searchsorted(ti, i, side='right') - 1
        if j < 0: continue
        hr = (x.t[i] - t5[ti[j]]) / H; u = int(s[i])
        if K[j][1] != u or not .1 < hr <= 24 or not in_day_window(x.mk[i]) or not x.vr[i] < 1 or not np.isfinite(x.A[i]): continue
        if i - last <= 6: last = i; continue                                 # a repeated break within 30 minutes is the same signal
        last = i
        out.append(dict(sys='day', far=u * (x.c[i - 1] - c3[i - 1]) / x.A[i] >= 1.5, day=x.dk[i], typ='C', t=x.t[i], u=u, E=x.c[i] + (SPREAD['XAU'] if u > 0 else 0), d=.2 * x.A[i], A=x.A[i], lv=U[i] if u > 0 else D[i], lt=x.dk[i], why=f"пробито межу Азії 02–10 після взяття денного фрактала"))
    out.sort(key=lambda q: q['t']); cnt = {}; keep = []                 # at most three a day; a signal dropped by the 3-day-move filter also takes a place
    for e in out:
        cnt[e['day']] = cnt.get(e['day'], 0) + 1
        if cnt[e['day']] <= 3 and not e['far']: keep.append(e)
    return keep, K, F[F.j < 0]

def day_prep(x, K, F):
    """zones to announce now: an untouched daily fractal within 0.1 ADR, an edge of the Asia range within 0.1 ADR"""
    A = x.A[-1]; p = x.price; out = []; mk, dk = clock(x.all, 5); m = int(mk[-1]) - 1
    if not np.isfinite(A) or not in_day_window(m): return out
    c3 = x.all.c.values[-829] if len(x.all) > 829 else np.nan; t5 = x.all.t.values.astype('datetime64[ns]')
    done = {q[1] for q in K if dk[q[0]] == dk[-1]}
    for u in (1, -1):
        if u in done: continue
        q = F[(F.u == u) & (u * (F.L - p) > 0)]
        if len(q):
            r = q.loc[(u * q.L).idxmin()]
            if u * (r.L - p) <= .1 * A and u * (r.L - c3) / A < 1.5:
                out.append(dict(sys='day', id=f'dA{u}{r.L:.2f}', u=u, lv=r.L, E=r.L, d=.2 * A, A=A, ch='61%', lead='зазвичай за 8 хв', what=f"денний фрактал {pd.Timestamp(r.t):%d.%m}: {r.L:.2f}", how='Вхід на самому рівні, можна відкладеним стоп-ордером'))
    if K and m > 600:
        i, u, _, _ = K[-1]; w = (x.dk == dk[-1]) & (x.mk > 120) & (x.mk <= 600); hr = (t5[-1] - t5[i]) / H
        if w.sum() > 60 and .1 < hr <= 24 and x.vr[-1] < 1:
            L = x.h[w].max() if u > 0 else x.l[w].min(); g = u * (L - p) / A
            if 0 <= g <= .1 and u * (p - c3) / A < 1.5:
                E = L + u * .025 * A; out.append(dict(sys='day', id=f'dC{u}{L:.2f}', u=u, lv=L, E=E, d=.2 * A, A=A, ch='65%', lead='зазвичай за 32 хв', what=f"межа Азії 02–10: {L:.2f}", how=f"Вхід, коли свічка 5m закриється {'вище' if u > 0 else 'нижче'} межі"))
    return out

# ---------------------------------------------------------------- imbalances
def zones(b, u, n):
    """imbalances in favour of u, prices multiplied by u: b = index where known, dead = index of the first close beyond"""
    h, l, c = (b['h'], b['l'], b['c']) if u > 0 else (-b['l'], -b['h'], -b['c']); i = np.where(l[2:] > h[:-2])[0] + 2; bot, top = h[i - 2], l[i]; dead = np.full(len(i), n + 9)
    for j, (k, q) in enumerate(zip(i, bot)):
        w = np.where(c[k + 1:] < q)[0]
        if len(w): dead[j] = b['e'][k + 1 + w[0]]
    return pd.DataFrame(dict(b=b['e'][i], bot=bot, top=top, dead=dead, i=i))

def done_bars(x, tf):
    """bars of the timeframe that are complete: the last one counts only when its last 5m candle has closed"""
    b = bars(x.d, tf); full = pd.Timestamp(x.t[-1] + MIN5).floor(tf) != pd.Timestamp(x.t[-1]).floor(tf)
    if not full: b = {k: v[:-1] for k, v in b.items()}
    return b

def flow4(x):
    b = done_bars(x, '4h'); f = np.zeros(x.n); U, D = zones(b, 1, x.n), zones(b, -1, x.n)
    ev = np.r_[U.b.values, D.b.values, D.dead.values, U.dead.values]; sg = np.r_[np.ones(len(U)), -np.ones(len(D)), np.ones(len(D)), -np.ones(len(U))]
    m = ev < x.n; o = np.argsort(ev[m], kind='stable'); f[ev[m][o].astype(int)] = sg[m][o]; return pd.Series(f).replace(0, np.nan).ffill().fillna(0).values

# ---------------------------------------------------------------- GER40
def ger(x, since):
    out = []; F4 = x.F4 if getattr(x, 'F4', None) is not None else flow4(x); b5, b15 = done_bars(x, '5min'), done_bars(x, '15min'); z5, z15 = zones(b5, -1, x.n), zones(b15, -1, x.n); h, l, c, o = x.h, x.l, x.c, x.o
    body = pd.Series(np.abs(c - o)).rolling(20).mean().shift(1).values; fh = np.full(x.n, np.nan); w = frac(h); fh[w + 2] = h[w]; fh = pd.Series(fh).ffill().values; e15 = np.zeros(x.n, bool); e15[b15['e']] = True; today = None
    for dd in np.unique(x.dk[x.t >= since]):
        ix = np.where(x.dk == dd)[0]; w = ix[(x.mk[ix] > 540) & (x.mk[ix] <= 600)]; A = x.A[ix[0]]
        if len(w) <= 4 or not np.isfinite(A): continue
        L = l[w].min(); Lt = x.t[w[np.argmin(l[w])]]; q = ix[(ix > w[-1]) & (l[ix] < L)]; st = dict(L=L, Lt=Lt, A=A, sw=None, F4=F4[ix[-1]], day=dd, hit=False); today = st
        if not len(q): continue
        sw = int(q[0]); st['sw'] = x.t[sw]; ext = l[sw]; kx = sw; done = set(); got = False
        if x.mk[sw] > 1140: continue
        for y in range(sw, min(sw + 37, ix[-1] + 1)):
            if l[y] < ext: ext = l[y]; kx = y
            hit = []
            if c[y] > L:
                for z, key in ((z5, 'inv5'), (z15, 'inv15')):
                    if key in done or (key == 'inv15' and not e15[y]): continue
                    j = np.searchsorted(z.b.values, y, side='left') - 1
                    if j >= 0 and z.b.values[j] > sw - 72 and c[y] > -z.bot.values[j]: hit.append(key)
                if 'disp' not in done and c[y] > fh[y - 1] > c[y - 1] and c[y] - o[y] > 1.5 * body[y]: hit.append('disp')
            for key in hit:
                done.add(key); E = c[y] + SPREAD['GER']; S = ext - .02 * A; r = E - S
                if got or not 600 <= x.mk[y] <= 780 or x.news[y] or not .04 * A <= r <= .6 * A or F4[y] <= 0: continue
                got = True; st['hit'] = True
                out.append(dict(sys='ger', typ=key, t=x.t[y], u=1, E=E, d=r, A=A, lv=L, lt=Lt, why='знято мінімум 09–10, ' + dict(inv5='5m закрилась вище імбалансу падіння', inv15='15m закрилась вище імбалансу падіння', disp='сильна свічка 5m вгору')[key]))
            if len(done) == 3 or got: break
        st['over'] = not got and len(ix) and x.t[ix[-1]] - x.t[sw] > np.timedelta64(185, 'm')
    return out, today

def ger_prep(x, st):
    if not st or st['hit'] or st['F4'] <= 0 or st.get('over'): return []
    mk, dk = clock(x.all, 5); A, L = st['A'], st['L']
    if dk[-1] != st['day'] or not 600 < mk[-1] <= 780: return []
    if x.price > L + (.05 if st['sw'] is None else .15) * A or mk[-1] > 765 and st['sw'] is None: return []
    E = L + .076 * A
    return [dict(sys='ger', id=f'g{L:.1f}', u=1, lv=L, E=E, d=.19 * A, A=A, ch='63%', lead='зазвичай за 29 хв', what=f"мінімум 09–10: {L:.1f}" + (' (вже знято)' if st['sw'] is not None else ''), how='Вхід, коли після зняття ціна повернеться вище і зламає 5m')]

# ---------------------------------------------------------------- gold near the record high
def ath(x, since):
    """-> (entries, open zones). Works only while the price is within 0.5 ADR of the record high"""
    h, l, c, o, A, n = x.h, x.l, x.c, x.o, x.A, x.n; top = np.maximum(np.maximum.accumulate(h), ATH0) if x.d.t.iloc[-1] > pd.Timestamp('2026-01-29') else np.maximum.accumulate(h)
    op = pd.Series(o).groupby(x.dk).transform('first').values; near = (top - c) / A < .5; Z = []; out = []
    a0 = int(np.searchsorted(x.t, since))
    if not near[max(a0 - 40, 0):].any(): return out, Z, float((top[-1] - c[-1]) / A[-1])
    z5 = zones(done_bars(x, '5min'), -1, n); zb, zf = z5.b.values, -z5.bot.values; fh = np.full(n, np.nan); w = frac(h); fh[w + 2] = h[w]; fh = pd.Series(fh).ffill().values
    def trig(k0, src, lim):
        kx = k0; ext = l[k0]; y = k0
        for y in range(k0, min(k0 + 24, n)):
            if l[y] < ext: ext = l[y]; kx = y
            if lim is not None and l[y] < lim - .3 * A[y]: return
            if y < kx or not np.isfinite(A[y]): continue
            j = np.searchsorted(zb, y, side='left') - 1; inv = j >= 0 and zb[j] > k0 - 24 and c[y] > zf[j] and c[y] > o[y]; sh = c[y] > fh[y - 1] >= c[y - 1]
            if not (inv or sh): continue
            if x.news[y] or not .04 * A[y] <= c[y] + .33 - ext + .02 * A[y] <= .5 * A[y]: return
            if not near[y] or (c[y] - op[y]) / A[y] <= .25: return
            E = c[y] + SPREAD['XAU']; d = max(E - (l[max(0, y - 3):y + 1].min() - .01 * A[y]), .05 * A[y])
            if d <= .5 * A[y]: out.append(dict(sys='ath', typ=src, t=x.t[y], u=1, E=E, d=d, A=A[y], lv=l[k0], lt=x.t[k0], why=f'ціна біля історичного максимуму, {src}, потім 5m розвернулась вгору'))
            return
        if y == n - 1 and y < k0 + 23 and near[y] and (c[y] - op[y]) / A[y] > .2: Z.append((k0, src, ext, A[y]))
    for tf, nm in (('30min', 'імбаланс 30m'), ('1h', 'імбаланс 1h'), ('4h', 'імбаланс 4h')):
        e_ = 276 if tf != '4h' else 1104
        for b, bot, tp, dead, _ in zones(done_bars(x, tf), 1, n).itertuples(index=False):
            if b + e_ < a0 - 30: continue
            w = np.where(l[b + 1:min(b + e_, n)] <= tp)[0]
            if len(w): trig(int(b + 1 + w[0]), 'відкат в ' + nm, bot)
    b1 = done_bars(x, '1h'); q = -b1['l']
    for i in frac(q):
        k = b1['e'][i + 2]
        if k + 552 < a0 - 30: continue
        w = np.where(l[k + 1:min(k + 552, n)] < b1['l'][i])[0]
        if len(w): trig(int(k + 1 + w[0]), 'зняття фрактала 1h', None)
    u = {}
    for e in out: u.setdefault(e['t'], e)
    return [u[k] for k in sorted(u) if k >= since], Z, float((top[-1] - c[-1]) / A[-1])

def ath_prep(x, Z):
    if not Z: return []
    k0, src, ext, A = max(Z, key=lambda q: q[0]); E = x.price; d = max(E - ext + .01 * A, .05 * A)
    return [dict(sys='ath', id=f'm{str(x.t[k0])[:16]}', u=1, lv=x.l[k0], E=E, d=d, A=A, ch='74%', lead='зазвичай за 25 хв', what=f'ціна біля історичного максимуму, {src}', how='Вхід, коли 5m розвернеться вгору')]

# ---------------------------------------------------------------- gold, night
NIGHT = ['розмах доби', 'жваві 2 години', 'місячний рух', 'місце до фрактала 4h', 'долар у наш бік']
def usd5(fx, t):
    """sum of the 5-day log changes of the dollar pairs, + = the dollar falls. fx: {pair: 5m candles in the server clock}"""
    s = 0.
    for p in ('EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF'):
        if p not in fx or len(fx[p]) < 1381: return np.nan
        d = fx[p]; i = int(np.searchsorted(d.t.values.astype('datetime64[ns]'), TS(pd.Timestamp(t).floor('5min')) - MIN5, side='right')) - 1
        if i < 1380: return np.nan
        s += np.log(d.c.values[i] / d.c.values[i - 1380]) * (-1 if p.startswith('USD') else 1)
    return s

def night_cond(x, i, price, u, L4, fx, t):
    """x: closed 5m candles, i = index of the last one known at that moment"""
    A = x.A[i]; h, l, c = x.h, x.l, x.c; rg = h - l; a = max(0, i - 275); r = {}
    r[NIGHT[0]] = (h[a:i + 1].max() - l[a:i + 1].min()) / A > .8
    w = np.arange(i - 23, i + 1); use = []
    for q in w:
        s = np.where((x.mk[:q] == x.mk[q]))[0][-40:]
        if len(s): use.append(rg[s].mean())
    r[NIGHT[1]] = rg[w].mean() / np.mean(use) > .98
    r[NIGHT[2]] = i >= 5520 and u * (price - c[i - 5520]) / A > 1.6
    t = TS(t); f = L4[(L4.u == u) & (L4.known <= t) & (u * (L4.L - price) > 0) & (L4.touch.isna() | (L4.touch > t))]
    r[NIGHT[3]] = len(f) == 0 or (u * (f.L - price)).min() / A > .3
    v = usd5(fx, t); r[NIGHT[4]] = bool(u * v > .02) if np.isfinite(v) else False
    return r, i >= 1380 and u * (price - c[i - 1380]) / A > 1

def choch(h, l, c, k, s, L, W):
    """after the sweep at minute k of level L (s=+1: a high): first close back inside and beyond the last 1m swing made before the extreme"""
    e = h[k] if s > 0 else l[k]; kx = k; n = len(c)
    for q in range(k + 1, min(k + W, n - 1) + 1):
        if (h[q] >= e) if s > 0 else (l[q] <= e): e = h[q] if s > 0 else l[q]; kx = q; continue
        if not (c[q] < L if s > 0 else c[q] > L): continue
        for j in range(kx - 1, max(kx - 180, 5), -1):
            if j + 3 > q: continue
            v = l if s > 0 else -h
            if all(v[j] < v[j - z] and v[j] <= v[j + z] for z in (1, 2, 3)):
                if (c[q] < l[j]) if s > 0 else (c[q] > h[j]): return q, e
                break
    return -1, e

def night(x, m1, fx, since, LV=None):
    """m1: 1m candles of the last hours (server clock), closed. -> entries"""
    if len(m1) < 100: return []
    d = m1.reset_index(drop=True); t = d.t.values.astype('datetime64[ns]'); o, h, l, c = [d[q].values.astype(float) for q in 'ohlc']; mk, dk = clock(d, 1); n = len(d); K = []; t1 = t[0]
    LV = LV or {tf: levels(x.mix, tf) for tf in ('1h', '4h', '1D')}
    if n < 100: return []
    for tf in ('1h', '4h', '1D'):
        f = LV[tf]; f = f[f.touch.notna() & (f.touch.values >= t1)]
        for r in f.itertuples():
            k = int(np.searchsorted(t, TS(r.touch))); k = max(k, int(np.searchsorted(t, TS(r.known))))
            z = np.where((h[k:k + 6] >= r.L) if r.u > 0 else (l[k:k + 6] <= r.L))[0]
            if not len(z): continue
            k += int(z[0])
            if k and r.u * (r.L - c[k - 1]) > 0: K.append((k, r.u, r.L, 60, 'зняла фрактал ' + tf))
    bj = (M.to_utc(d.t.values) + pd.Timedelta(minutes=1)).tz_convert('Asia/Shanghai'); bm = np.asarray(bj.hour * 60 + bj.minute)
    for k in np.where(bm == 540)[0]:
        if k < 90: continue
        for s, L in ((1, h[k - 89:k + 1].max()), (-1, l[k - 89:k + 1].min())):
            z = np.where((h[k + 1:k + 61] >= L) if s > 0 else (l[k + 1:k + 61] <= L))[0]
            if len(z): K.append((k + 1 + int(z[0]), s, L, 60, 'зробила хибний рух на відкритті Шанхая'))
    b = done_bars(x, '15min'); A = x.A[-1]
    for u in (1, -1):
        gap = (b['l'][2:] - b['h'][:-2]) if u > 0 else (b['l'][:-2] - b['h'][2:]); Ab = x.A[b['e'][2:]]
        for i in np.where(gap > .05 * Ab)[0] + 2:
            t0 = x.t[b['e'][i]] + MIN5
            if t0 < x.t[-1] - np.timedelta64(3, 'D') or t0 > t[-1]: continue
            L = b['l'][i] if u > 0 else b['h'][i]; a = np.searchsorted(x.t, t0); z = np.where((x.l[a:] <= L) if u > 0 else (x.h[a:] >= L))[0]
            if len(z) and x.t[a + z[0]] + MIN5 <= t1: continue
            a = int(np.searchsorted(t, t0)); z = np.where((l[a:] <= L) if u > 0 else (h[a:] >= L))[0]
            if len(z) and (t[a + z[0]] - t0) / np.timedelta64(1, 'm') < 1440: K.append((a + int(z[0]), -u, L, 90, 'повернулась в імбаланс 15m'))
    C = []; med = pd.Series(h - l).rolling(60).median().values
    for k, s, L, W, nm in K:
        q, ex = choch(h, l, c, k, s, L, W)
        if q < 0 or not 120 <= mk[q] <= 300 or t[q] < since: continue
        u = -s; i = int(np.searchsorted(x.t, t[q] + np.timedelta64(1, 'm') - MIN5, side='right')) - 1; Aq = x.A[i]
        sp = SPREAD['XAU']; S = ex - u * .01 * Aq; E = c[q] + (sp if u > 0 else 0); S1 = S + (sp if u < 0 else 0); r = u * (E - S1)      # a sale is closed by the ask price: its stop stands a spread further
        if not .015 * Aq < u * (c[q] - S) < .15 * Aq or not u * (c[q] - o[q]) / max(med[q], 1e-9) <= 1.5: continue
        cd, wk = night_cond(x, i, c[q], u, LV['4h'], fx, t[q])
        if not wk or sum(cd.values()) < 3: continue
        C.append(dict(sys='ngt', typ=nm, t=t[q], u=u, E=E, d=r, A=Aq, lv=L, lt=t[k], ex=ex, cond=cd, why=f"ціна {nm} і зламала 1m назад; умов {sum(cd.values())} з 5"))
    C.sort(key=lambda q: q['t']); out = []
    for e in C:                                                        # 30 minutes apart, a new extreme, at most 5 a night
        p = [q for q in out if q['t'].astype('datetime64[D]') == e['t'].astype('datetime64[D]')]
        if p and ((e['t'] - p[-1]['t']) / np.timedelta64(1, 'm') < 30 or abs(e['ex'] - p[-1]['ex']) < 1e-9 or len(p) >= 5): continue
        out.append(e)
    return out

def night_prep(x, LV4, fx):
    mk, dk = clock(x.all, 5)
    if not 120 < mk[-1] <= 270: return []
    i = x.n - 1; u = 1 if x.price > x.c[max(0, i - 1380)] else -1; cd, wk = night_cond(x, i, x.price, u, LV4, fx, x.t[-1] + MIN5)
    if not wk or sum(cd.values()) < 3: return []
    return [dict(sys='ngt', id='n', u=u, lv=None, E=None, d=None, A=x.A[-1], ch='18%', lead='до 05:00', what=f"ніч підходить: {sum(cd.values())} з 5 умов (" + ', '.join(k for k, v in cd.items() if v) + ')', how='Вхід, коли ціна зробить хибний рух і зламає 1m назад')]
