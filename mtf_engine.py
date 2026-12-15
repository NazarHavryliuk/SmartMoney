#!/usr/bin/env python3
"""Two-timeframe engine v2 (strategy v2 draft): H1 context + M5 entry model, both on the Structure v8.5 engine.

  H1  : trend (dir); liquidity pools = unswept 1h fractals (FRACTAL_N candles on each side, known FRACTAL_N candles later).
        A fractal is tagged when it is also a v8.5 structural point, the previous day's high / low or the Asia high / low.
        POOL_MODE = 'classic' keeps the first v2 definition: structural points + previous-day high/low + Asia high/low, fractal or not
  sweep: an M5 bar trades beyond a pool; the idea lives SWEEP_TTL bars
  clock: MT5 server time = New York + 7 h; session windows and the Asia range are taken on the Kyiv wall clock (to_kyiv), the day (PDH / PDL) is the server day
  M5  : structure break (CHoCH / BOS of the v8.5 engine on M5) against the sweep, with the close back behind the swept level
  rules: entries only inside SESSIONS (Kyiv clock), one per window per day, one open trade; TREND_ONLY = only in the direction of the 1h trend
  entry variants : mkt = close of the break bar, rx50 = limit at 50 % of the impulse (sweep extreme -> break close)
  stop : beyond the sweep extreme (+ buffer + spread)
  target variants: pool = nearest opposite H1 pool giving 2..4R (spec v1 rule), fix2 / fix3 = fixed 2R / 3R
No look-ahead: an H1 point is used only from the H1 bar where it was drawn (and dropped where it was erased);
decisions are taken at the close of an M5 bar, fills start with the next bar.
Usage: python3 mtf_engine.py EURUSD|XAUUSD
"""
import os, sys, numpy as np, pandas as pd
BASE = os.environ.get('SM_BASE', '/home/claude')          # folder with the engine files and data/ (the monitor on GitHub sets SM_BASE to the repository)
sys.path.insert(0, BASE)
from struct_v8 import v8
from struct_v5 import atr14

CFG = dict(spikeBars=1, revRetr=75, stepMax=3, rangeMin=5)
PAIR = {'EURUSD': dict(pip=1e-4, point=1e-5, buf=1e-4, cost=0.7e-4),      # cost = commission round trip, in price units
        'GBPUSD': dict(pip=1e-4, point=1e-5, buf=1e-4, cost=0.7e-4),
        'XAUUSD': dict(pip=0.1, point=0.01, buf=1.0, cost=0.35)}
# Entry windows on the Kyiv wall clock (minutes of the day), one trade per window per day.
# Rules of 13.12.2026 (Nazar): entries from 09:00 to 22:00, always with the 1h trend. The first v2 runs used London 10:00-13:00 + New York 15:30-18:30, both directions.
# an entry happens at the close of a 5m candle; a window (a, b) takes closes with a < minute <= b: 09:00 .. 13:55 and 15:00 .. 22:00.
# 14:00-15:00 is skipped: the hour before the New York session opens
# rule of 13.12 (Nazar): no entries 09:00-10:00 either, London opens at 10:00 Kyiv
# rule of 14.12 (after the marking of 33 setups, accepted by Nazar): the last entry is at 20:00 and an open trade is closed at 22:00 Kyiv (EOD)
SESSIONS = [('day', 10 * 60 - 5, 14 * 60 - 5), ('evening', 15 * 60 - 5, 20 * 60)]
SESSIONS_R7 = [('day', 10 * 60 - 5, 14 * 60 - 5), ('evening', 15 * 60 - 5, 22 * 60)]      # edition 7: entries until 22:00, trades held up to 3 days
EOD = 22 * 60             # minutes of the Kyiv day: pass simulate(eod=EOD) to close open trades at 22:00
NEWS_CUR = {'EURUSD': ('EUR', 'USD'), 'GBPUSD': ('GBP', 'USD'), 'XAUUSD': ('USD',)}       # whose red news count for a pair
SESSIONS_R4 = [('day', 9 * 60, 15 * 60 + 30), ('evening', 15 * 60 + 30, 22 * 60)]
SESSIONS_V2A = [('London', 10 * 60, 13 * 60), ('NewYork', 15 * 60 + 30, 18 * 60 + 30)]
MAX_CONT = 3              # model 'leg': how many times the 5m structure may continue (BOS towards the sweep) after the first sweep before the idea is dropped
IDEA_TTL = 144            # model 'leg': 5m bars an idea may wait for the 5m break (12 h)
NEWS_FILE = BASE + '/data/news_high.csv'   # high-importance EUR and USD events (TradingView calendar), columns utc, cur, country, title
NEWS_PAD = 15             # no entry from 15 minutes before to 15 minutes after such an event; rate decisions block until +90 min (press conference)
MIN_RR = 2.0               # rule of 15.12 (Nazar): only trades whose target is at least 2 stops away
MIN_SPEED = 0.5           # model 'leg': the 5m break must travel at least this many 5m ATR per candle from the sweep extreme (a real impulse)
MAX_RUN_H1 = None         # model 'leg': optional cap on the strongest 1-hour stretch of the move against the trade, in 1h ATR. Off: on 13.12.2026 no threshold separated the trades reliably
CLEG_ATR = 4.0            # model 'leg': the last leg against the trade = the move into the sweep extreme without a pullback of this many 5m ATR
TREND_ONLY = True         # take a setup only when its direction equals the 1h trend (v8.5 dir) at the sweep
SWEEP_TTL = 18            # M5 bars an idea lives after the sweep (90 min)
RX_TTL = 12               # M5 bars to wait for the reaction entry
MIN_AGE_H = 4             # a structural pool must be at least this many hours old
MAX_AGE_H = 360           # ... and not older than this many H1 bars
MAX_HOLD = 864            # M5 bars (3 days)
POOL_MODE = 'fractal'     # 'fractal': a sweep idea starts only when an unswept 1h fractal is taken; 'classic': 1h structural points + previous day + Asia (v2 baseline)
FRACTAL_N = 2             # candles on each side of a 1h fractal
STRUCT_WICK = True        # level of a structural pool = wick extreme of the 1h point (False = the drawn level, which may be the body)


def load_m5(pair):
    df = pd.read_csv(f'{BASE}/data/{pair}_M5.csv', sep='\t'); df['t'] = pd.to_datetime(df['<DATE>'] + ' ' + df['<TIME>'])
    df = df.rename(columns={'<OPEN>': 'o', '<HIGH>': 'h', '<LOW>': 'l', '<CLOSE>': 'c', '<SPREAD>': 'spread'})[['t', 'o', 'h', 'l', 'c', 'spread']]
    return df.reset_index(drop=True)

def to_h1(m5):
    g = m5.groupby(m5.t.dt.floor('h'))
    return pd.DataFrame(dict(t=g.t.first().dt.floor('h').values, o=g.o.first().values, h=g.h.max().values, l=g.l.min().values, c=g.c.last().values))

# Timeframes of the model 'leg'. Default: context 1h (structure, range, liquidity levels), entry candles 5m, the two higher trends 4h and 1D.
# set_tf('4h', 15, (('h4', '1D', 24), ('d1', '1D', 24))) runs the same rules on 4h + 15m with the daily trend as the higher one (test of 15.12.2026);
# all the limits counted in candles (idea life, entry within 18 candles, fractal widths, pool age) then mean candles of those timeframes
CTX = '1h'; BAR = 5; UPS = (('h4', '4h', 4), ('d1', '1D', 24))

def set_tf(ctx='1h', bar=5, ups=(('h4', '4h', 4), ('d1', '1D', 24))):
    global CTX, BAR, UPS
    CTX, BAR, UPS = ctx, bar, ups

def to_ctx(m5):
    """context candles built from the entry candles"""
    g = m5.groupby(m5.t.dt.floor(CTX))
    return pd.DataFrame(dict(t=g.t.first().dt.floor(CTX).values, o=g.o.first().values, h=g.h.max().values, l=g.l.min().values, c=g.c.last().values))

def to_bars(m5, minutes):
    """5m candles -> candles of the given length; spread = of the last 5m candle inside, sprx = the widest inside (for stops of shorts held through the rollover)"""
    g = m5.groupby(m5.t.dt.floor(f'{minutes}min'))
    return pd.DataFrame(dict(t=g.t.first().dt.floor(f'{minutes}min').values, o=g.o.first().values, h=g.h.max().values, l=g.l.min().values, c=g.c.last().values, spread=g.spread.last().values, sprx=g.spread.max().values))

def to_utc(ts):
    """server clock (New York + 7 h) -> UTC, tz-aware"""
    x = pd.DatetimeIndex(pd.to_datetime(ts)) - pd.Timedelta(hours=7)
    return x.tz_localize('America/New_York', ambiguous='NaT', nonexistent='shift_forward').tz_convert('UTC')

def to_kyiv(ts):
    """server clock -> Kyiv wall clock (naive); differs from the server by 1 h in the weeks when only one of US / EU is on summer time"""
    return to_utc(ts).tz_convert('Europe/Kiev').tz_localize(None)

def session(ts_close):
    """ts_close: Kyiv wall clock of the bar close"""
    m = ts_close.hour * 60 + ts_close.minute
    for name, a, b in SESSIONS:
        if a < m <= b: return name
    return None


def setups(pair, ttl=SWEEP_TTL, m5cfg=None, need_back=True, clock='kyiv'):
    """-> list of setups (one per sweep idea that got an M5 break) + data needed to simulate them"""
    P = PAIR[pair]; m5 = load_m5(pair); h1 = to_h1(m5)
    o, h, l, c = [m5[x].values.astype(float) for x in 'ohlc']; spr = m5.spread.values * P['point']; T = m5.t.values; n = len(m5)
    # ---- H1 context
    v8(h1, **CFG); lifeH = sorted(v8.life, key=lambda r: r['born']); dirH = v8.trace['dir'].copy(); rngH = v8.trace['rng'].copy(); tH = h1.t.values; hH = h1.h.values; lH = h1.l.values
    # ---- M5 structure breaks
    _, evM, _ = v8(m5, **(m5cfg or CFG))
    brk = np.zeros(n, int)
    for i, name, _ in evM:
        if name.endswith('_up'): brk[i] = 1
        elif name.endswith('_down'): brk[i] = -1
    # ---- which H1 bar is complete at the close of each M5 bar
    hpos = np.searchsorted(tH, m5.t.dt.floor('h').values)
    done = hpos - np.where(m5.t.dt.minute.values == 55, 0, 1)
    tk = to_kyiv(m5.t.values) if clock == 'kyiv' else pd.DatetimeIndex(m5.t.values)      # clock for the session windows and the Asia range
    day = m5.t.dt.normalize().values; minute = np.asarray(tk.hour * 60 + tk.minute)
    dd = m5.groupby(m5.t.dt.normalize()).agg(hi=('h', 'max'), lo=('l', 'min'), ih=('h', 'idxmax'), il=('l', 'idxmin')); days = dd.index.values; dHi = dd.hi.values; dLo = dd.lo.values
    dHiT = T[dd.ih.values]; dLoT = T[dd.il.values]                 # the bar that made the day's high / low

    # ---- 1h fractals: (index of the bar that confirms it, index of the fractal bar, side, level)
    fr = []; N = FRACTAL_N
    if POOL_MODE == 'fractal':
        for i in range(N, len(hH) - N):
            if hH[i] > hH[i - N:i].max() and hH[i] >= hH[i + 1:i + 1 + N].max(): fr.append((i + N, i, 1, hH[i]))
            if lH[i] < lH[i - N:i].min() and lH[i] <= lH[i + 1:i + 1 + N].min(): fr.append((i + N, i, -1, lH[i]))
        fr.sort()
    fi = 0
    pools = []            # dict(level, side(+1 high / -1 low), kind, tb (time of the point), alive)
    li = 0; lastDone = -1; curDay = None; asiaDone = False; aHi = -np.inf; aLo = np.inf; aHiT = None; aLoT = None; sweeps = []
    cand = {1: None, -1: None}      # active sweep idea per swept side
    out = []
    for k in range(n):
        # -- day pools
        if day[k] != curDay:
            curDay = day[k]; asiaDone = False; aHi = -np.inf; aLo = np.inf
            pools = [p for p in pools if p['kind'] in ('struct', 'frac')]
            di = np.searchsorted(days, curDay)
            if di > 0:
                pools.append(dict(level=dHi[di - 1], side=1, kind='PDH', tb=dHiT[di - 1], alive=True)); pools.append(dict(level=dLo[di - 1], side=-1, kind='PDL', tb=dLoT[di - 1], alive=True))
        if 120 <= minute[k] < 540:
            if h[k] > aHi: aHi = h[k]; aHiT = T[k]
            if l[k] < aLo: aLo = l[k]; aLoT = T[k]
        elif minute[k] >= 540 and not asiaDone and np.isfinite(aHi):
            asiaDone = True
            pools.append(dict(level=aHi, side=1, kind='Asia', tb=aHiT, alive=True)); pools.append(dict(level=aLo, side=-1, kind='Asia', tb=aLoT, alive=True))
        # -- structural pools known at the close of the previous M5 bar
        dprev = done[k - 1] if k > 0 else -1
        if dprev != lastDone:
            lastDone = dprev
            while li < len(lifeH) and lifeH[li]['born'] <= dprev:
                r = lifeH[li]; li += 1
                k0 = np.searchsorted(T, tH[r['b']] + np.timedelta64(1, 'h'))          # first M5 bar after the point's H1 bar
                wick = hH[r['b']] if r['k'] == 1 else lH[r['b']]
                lv = wick if STRUCT_WICK else r['p']               # liquidity rests beyond the wick of the swing; the drawn point is often its body
                if k0 < k:
                    if (r['k'] == 1 and h[k0:k].max() > lv) or (r['k'] == -1 and l[k0:k].min() < lv): continue     # already taken
                pools.append(dict(level=lv, side=r['k'], kind='struct', tb=tH[r['b']], alive=True, rec=r, wick=wick))
            while fi < len(fr) and fr[fi][0] <= dprev:
                _, b, sd, lv = fr[fi]; fi += 1
                k0 = np.searchsorted(T, tH[b] + np.timedelta64(1, 'h'))
                if k0 < k and ((sd == 1 and h[k0:k].max() > lv) or (sd == -1 and l[k0:k].min() < lv)): continue          # already taken
                pools.append(dict(level=lv, side=sd, kind='frac', tb=tH[b], alive=True))
            pools = [p for p in pools if p['alive'] and not (p['kind'] == 'struct' and (p['rec']['dead'] is not None and p['rec']['dead'] <= dprev or (T[k] - p['tb']) > np.timedelta64(MAX_AGE_H, 'h')))
                     and not (p['kind'] == 'frac' and (T[k] - p['tb']) > np.timedelta64(MAX_AGE_H, 'h'))]
        # -- sweeps on this bar
        for side in (1, -1):
            hit = [p for p in pools if p['alive'] and p['side'] == side and ((side == 1 and h[k] > p['level']) or (side == -1 and l[k] < p['level']))
                   and (p['kind'] != 'struct' or (T[k] - p['tb']) >= np.timedelta64(MIN_AGE_H, 'h'))]
            if hit:
                for p in hit: p['alive'] = False
                BIT = {'struct': 1, 'PDH': 2, 'PDL': 4, 'Asia': 8, 'frac': 16}
                if POOL_MODE == 'fractal':
                    fh = [p for p in hit if p['kind'] == 'frac']
                    if not fh: continue                        # a level that is not a 1h fractal does not start an idea
                    best = max(fh, key=lambda p: side * p['level'])
                    lv_f = [p['level'] for p in fh]
                    tagged = {p['kind'] for p in hit if any(abs(p['level'] - x) < 1e-9 for x in lv_f)}
                    bcode = sum(BIT[x] for x in {p['kind'] for p in hit if abs(p['level'] - best['level']) < 1e-9})
                    hit = [p for p in hit if p['kind'] in tagged and any(abs(p['level'] - x) < 1e-9 for x in lv_f)]
                else:
                    best = max(hit, key=lambda p: side * p['level']); bcode = BIT[best['kind']]
                kinds = '+'.join(sorted({p['kind'] for p in hit}))
                cd = cand[side]
                ext = h[k] if side == 1 else l[k]
                if cd is not None: ext = max(ext, cd['ext']) if side == 1 else min(ext, cd['ext'])
                code = sum(BIT[x] for x in {p['kind'] for p in hit})
                sweeps.append(dict(k=k, side=side, code=code, ses=session(tk[k] + pd.Timedelta(minutes=5)), brk=False))
                cand[side] = dict(level=best['level'], kind=kinds, tb=best['tb'], code=code, bcode=bcode, sw=sweeps[-1], wick=best.get('wick', best['level']), bkind=best['kind'], t0=k, ext=ext, exp=k + ttl, hd=int(dirH[dprev]) if dprev >= 0 else 0, rng=bool(rngH[dprev]) if dprev >= 0 else False)
        # -- ideas: update extreme, look for the M5 break
        for side in (1, -1):
            cd = cand[side]
            if cd is None: continue
            cd['ext'] = max(cd['ext'], h[k]) if side == 1 else min(cd['ext'], l[k])
            if k > cd['exp']: cand[side] = None; continue
            if k > cd['t0'] and brk[k] == -side and (not need_back or side * (cd['level'] - c[k]) > 0):
                ses = session(tk[k] + pd.Timedelta(minutes=5)); cd['sw']['brk'] = True
                tdir = -side
                out.append(dict(k=k, t=pd.Timestamp(T[k]) + pd.Timedelta(minutes=5), tky=tk[k] + pd.Timedelta(minutes=5), dir=tdir, ext=cd['ext'], level=cd['level'], kind=cd['kind'], ses=ses,
                                h1dir=cd['hd'], model='A' if cd['hd'] == tdir else ('B' if cd['hd'] == -tdir else '0'), rng=cd['rng'], t0=cd['t0'], tb=cd['tb'], code=cd['code'], bcode=cd['bcode'], wick=cd['wick'], bkind=cd['bkind'],
                                tgt=sorted([p['level'] for p in pools if p['alive'] and p['side'] == tdir and tdir * (p['level'] - c[k]) > 0], key=lambda x: tdir * x)))
                cand[side] = None
    return out, dict(o=o, h=h, l=l, c=c, spr=spr, T=T, n=n, P=P, sweeps=sweeps)


def load_news(pair=None):
    """-> (start, end, label) arrays in UTC seconds: the windows in which no entry is allowed; pair picks the currencies (default EUR and USD)"""
    try: df = pd.read_csv(NEWS_FILE)
    except FileNotFoundError: return np.array([]), np.array([]), []
    df = df[df.cur.isin(NEWS_CUR.get(pair, ('EUR', 'USD')))].copy(); df['_t'] = pd.to_datetime(df.utc, utc=True); df = df.sort_values('_t', kind='stable').reset_index(drop=True)
    t = pd.to_datetime(df.utc, utc=True).dt.tz_localize(None).values.astype('datetime64[s]').astype(np.int64)
    rate = df.title.str.startswith(('Interest Rate', 'Deposit Facility Rate')).values
    return t - NEWS_PAD * 60, t + np.where(rate, 90, NEWS_PAD) * 60, [f"{c} {x}" for c, x in zip(df.cur, df.title)]

def news_at(ts_utc, news):
    """label of the news window that contains this moment, or None"""
    a, b, lab = news
    if not len(a): return None
    i = int(np.searchsorted(a, ts_utc, side='right')) - 1
    for j in range(max(0, i - 6), i + 1):
        if a[j] <= ts_utc <= b[j]: return lab[j]
    return None


def last_points(life, n):
    """per bar: index of the bar of the right-most structural high / low that is drawn at that bar (-1 = none yet)"""
    born = sorted(life, key=lambda r: r['born']); lastH = np.full(n, -1); lastL = np.full(n, -1); alive = []; bi = 0
    for j in range(n):
        while bi < len(born) and born[bi]['born'] <= j: alive.append(born[bi]); bi += 1
        alive = [r for r in alive if r['dead'] is None or r['dead'] > j][-60:]
        for r in alive:
            if r['k'] == 1: lastH[j] = max(lastH[j], r['b'])
            else: lastL[j] = max(lastL[j], r['b'])
    return lastH, lastL


def setups_leg(pair, m5cfg=None, max_cont=None, ttl=None, need_back=False, trigger='v8', micro_ttl=12, prom_atr=1.5, f5n=2, frac_n=None, pool_depth=0.0, struct_free=True, corr_only=False, crown_min=0, m5=None):
    """Model 'leg' (Nazar, 13.12.2026): liquidity inside the current 1h range, entry on the 5m structure break, target = the 1h structural extreme.

      range  : the last drawn 1h structural low and the last drawn 1h structural high (v8.5 points as they stand at that hour)
      pools  : in an uptrend, unswept 1h fractal lows formed at or after the last structural low and not below it (that low itself included);
               mirrored for a downtrend. Only with the 1h trend.
      sweep  : a 5m bar trades through such a level. The 5m structure may then continue (BOS towards the sweep, re-sweeps) up to max_cont times.
      entry  : the 5m CHoCH against the approach (close of that bar). Stop behind the extreme of the sweep.
      target : the structural extreme on the other side: max(wick of the last structural high, highest high since the last structural low); mirrored.
    trigger = 'micro' (test of 13.12): the break is a 5m close beyond the last 5m fractal that precedes the sweep extreme (the nearest lower high /
    higher low), and it must come within micro_ttl candles of the first sweep; 'v8' = CHoCH of the v8.5 engine on 5m.
    trigger = 'frac' (Nazar, 13.12: 'a fractal break: a hump with 2+ candles on each side that stands out from the other fractals by depth'):
    the entry is a 5m close beyond the last such fractal of the approach (for a long: the last lower high before the sweep extreme)
    whose depth (topographic prominence: the smaller of the drops to its left and right before a higher high) is >= prom_atr x ATR(5m);
    the close must come within micro_ttl candles of the first sweep.
    pool_depth (Nazar, 13.12: 'the important fractal, the one that stands out; watch for ITS sweep'): a 1h fractal starts a sweep idea only when its
    depth is >= pool_depth x ATR(1h). Depth = the smaller of two moves away from it, both known at the moment of the sweep: on the left, back to the
    candle that traded beyond it (at most 240 h); on the right, from the fractal to the sweep. A shallow fractal that is taken simply dies.
    struct_free: the 1h structural point itself always counts, whatever its depth.
    corr_only (Nazar's sketch of 15.12, 'the structural liquidity that must be formed before a position is looked for'): in an uptrend the only
    level that starts an idea is the low of the current correction: a 1h fractal low (or the structural low) formed after the high of the range
    and still the lowest low since that high when it is taken. Lows inside the previous impulse and higher lows above the correction low do not count.
    'Formed' = pool_depth (the bounce from it, the 'crown', is at least that many ATR(1h)) and crown_min (at least that many confirmed 1h fractals
    of either side between the level and its sweep). Mirrored for a downtrend. Every setup carries crown_h (hours from the level to the sweep),
    crown_fr (those fractals), corr (the swept level was the correction extreme) and imb (the sweep ended inside an open 1h imbalance of the trend).
    Every setup carries impulse measures of the break (in 5m ATR): imp_atr = sweep extreme -> break close, body_atr = body of the break candle,
    leg_bars = candles from the extreme to the break, and appr = the 5m trend was pointing at the level when it was first swept."""
    max_cont = MAX_CONT if max_cont is None else max_cont; ttl = IDEA_TTL if ttl is None else ttl
    P = PAIR[pair]; m5 = load_m5(pair) if m5 is None else m5; h1 = to_ctx(m5)        # m5: candles given by the caller (the live monitor) instead of the file
    o, h, l, c = [m5[x].values.astype(float) for x in 'ohlc']; spr = m5.spread.values * P['point']; T = m5.t.values; n = len(m5)
    v8(h1, **CFG); lifeH = list(v8.life); dirH = v8.trace['dir'].copy(); rngH = v8.trace['rng'].copy(); tH = h1.t.values; hH = h1.h.values; lH = h1.l.values
    hiTF = {}
    for nm_, rule, hrs_ in UPS:
        g_ = h1.groupby(h1.t.dt.floor(rule)); hx = pd.DataFrame(dict(t=g_.t.first().dt.floor(rule).values, o=g_.o.first().values, h=g_.h.max().values, l=g_.l.min().values, c=g_.c.last().values))
        v8(hx, **CFG); end_ = hx.t.values + np.timedelta64(hrs_, 'h')
        hiTF[nm_] = (end_, v8.trace['dir'].copy())
    v8(h1, **CFG)
    lastHb, lastLb = last_points(lifeH, len(tH)); AH = atr14(hH, lH, h1.c.values); news = load_news(pair); eU = to_utc(T).tz_localize(None).values.astype('datetime64[s]').astype(np.int64)
    _, evM, _ = v8(m5, **(m5cfg or CFG)); dirM = v8.trace['dir'].copy(); A5 = atr14(h, l, c)
    choch = np.zeros(n, int); bos = np.zeros(n, int)
    for i, name, _ in evM:
        sgn = 1 if name.endswith('_up') else -1
        if name.startswith('CHoCH'): choch[i] = sgn
        elif name.startswith('BOS'): bos[i] = sgn
    hpos = np.searchsorted(tH, m5.t.dt.floor(CTX).values)
    done = hpos - np.where(((m5.t + pd.Timedelta(minutes=BAR)).dt.floor(CTX) != m5.t.dt.floor(CTX)).values, 0, 1)      # the context candle is complete at the close of its last entry candle
    tk = to_kyiv(m5.t.values)
    fr = []; N = FRACTAL_N if frac_n is None else frac_n
    for i in range(N, len(hH) - N):
        if hH[i] > hH[i - N:i].max() and hH[i] >= hH[i + 1:i + 1 + N].max(): fr.append((i + N, i, 1, hH[i]))
        if lH[i] < lH[i - N:i].min() and lH[i] <= lH[i + 1:i + 1 + N].min(): fr.append((i + N, i, -1, lH[i]))
    fr_by_bar = [0] * len(hH)
    for _, b_, _, _ in fr: fr_by_bar[b_] += 1
    # open 1h imbalances (three-candle gaps): (bar that completes it, side +1 = left by a move up, bottom, top)
    fvg = [(i + 1, 1, hH[i - 1], lH[i + 1]) for i in range(1, len(hH) - 1) if lH[i + 1] > hH[i - 1]] + [(i + 1, -1, hH[i + 1], lH[i - 1]) for i in range(1, len(hH) - 1) if hH[i + 1] < lH[i - 1]]
    fr.sort(); fi = 0; pools = []; seen_struct = set(); idea = {1: None, -1: None}; out = []; sweeps = []; lastDone = -1
    zb = []; zp = []; zk = []; zc = []; zs = 1; zx = h[0]; ze = 0     # 5m zigzag pivots: bar, price, kind, bar of confirmation (pullback of CLEG_ATR x ATR)
    for i in range(1, n):
        a_ = A5[i]
        if a_ != a_: continue
        if zs == 1:
            if h[i] > zx: zx = h[i]; ze = i
            elif zx - l[i] >= CLEG_ATR * a_: zb.append(ze); zp.append(zx); zk.append(1); zc.append(i); zs = -1; zx = l[i]; ze = i
        else:
            if l[i] < zx: zx = l[i]; ze = i
            elif h[i] - zx >= CLEG_ATR * a_: zb.append(ze); zp.append(zx); zk.append(-1); zc.append(i); zs = 1; zx = h[i]; ze = i
    zb = np.array(zb); zp = np.array(zp); zk = np.array(zk); zc = np.array(zc)
    f5H = np.zeros(n, bool); f5L = np.zeros(n, bool)                 # 5m fractals, f5n candles on each side
    for i in range(f5n, n - f5n):
        if h[i] > h[i - f5n:i].max() and h[i] >= h[i + 1:i + 1 + f5n].max(): f5H[i] = True
        if l[i] < l[i - f5n:i].min() and l[i] <= l[i + 1:i + 1 + f5n].min(): f5L[i] = True
    # depth (prominence) of every 5m fractal, in price: for a high, the smaller of the drops to the lowest low on each side
    # before price trades above it again (left: going back, right: going forward, capped at 288 candles); mirrored for a low
    promH = np.zeros(n); promL = np.zeros(n)
    for i in np.where(f5H)[0]:
        j = i - 1; lo1 = h[i]
        while j >= 0 and i - j <= 288 and h[j] <= h[i]: lo1 = min(lo1, l[j]); j -= 1
        j = i + 1; lo2 = h[i]
        while j < n and j - i <= 288 and h[j] <= h[i]: lo2 = min(lo2, l[j]); j += 1
        promH[i] = h[i] - max(lo1, lo2)
    for i in np.where(f5L)[0]:
        j = i - 1; hi1 = l[i]
        while j >= 0 and i - j <= 288 and l[j] >= l[i]: hi1 = max(hi1, h[j]); j -= 1
        j = i + 1; hi2 = l[i]
        while j < n and j - i <= 288 and l[j] >= l[i]: hi2 = max(hi2, h[j]); j += 1
        promL[i] = min(hi1, hi2) - l[i]
    hour = pd.Timedelta(CTX).to_timedelta64()             # length of one context candle (1 h by default)
    def hdir(q_, k):
        """trend of 4h ('h4') or 1D ('d1') known at the close of 5m bar k"""
        i_ = int(np.searchsorted(hiTF[q_][0], T[k] + np.timedelta64(BAR, 'm'), side='right')) - 1
        return int(hiTF[q_][1][i_]) if i_ >= 0 else 0
    def pclass(p, side, ref, kend, bL, bH):
        """A = the extreme of the current correction, B = a level above / below it formed after the range extreme, C = a level of the impulse (as in the sweep block, for the bars before kend)"""
        kS_ = int(np.searchsorted(T, tH[ref])); oth = bH if side == -1 else bL
        if kend <= kS_: return 'C'
        if side == -1:
            jx = kS_ + int(np.argmax(h[kS_:kend])); xb = int(hpos[jx]); kx = jx + 1
            if oth >= 0 and hH[oth] > h[jx]: xb = oth; kx = int(np.searchsorted(T, tH[oth] + hour))
        else:
            jx = kS_ + int(np.argmin(l[kS_:kend])); xb = int(hpos[jx]); kx = jx + 1
            if oth >= 0 and lH[oth] < l[jx]: xb = oth; kx = int(np.searchsorted(T, tH[oth] + hour))
        if p['b'] <= xb: return 'C'
        seg = (l[kx:kend] if side == -1 else h[kx:kend])
        return 'A' if (len(seg) == 0 or (side == -1 and seg.min() >= p['level'] - 1e-9) or (side == 1 and seg.max() <= p['level'] + 1e-9)) else 'B'
    live = None
    def pdepth(p, k, dprev):
        """depth of a 1h level in ATR(1h), with what is known at 5m bar k (the bar that takes it)"""
        b = p['b']; sd = p['side']; lv = p['level']; ex = lv
        for j in range(b - 1, max(-1, b - 241), -1):
            if (sd == 1 and hH[j] > lv) or (sd == -1 and lH[j] < lv): break
            ex = min(ex, lH[j]) if sd == 1 else max(ex, hH[j])
        left = abs(lv - ex); k0 = int(np.searchsorted(T, tH[b] + hour))
        right = (lv - l[k0:k].min() if sd == 1 else h[k0:k].max() - lv) if k0 < k else 0.0
        a = AH[dprev]
        return float(min(left, right) / a) if a == a and a > 0 else 0.0
    for k in range(n):
        dprev = done[k - 1] if k > 0 else -1
        if dprev != lastDone:
            lastDone = dprev
            new = []
            while fi < len(fr) and fr[fi][0] <= dprev:
                _, b, sd, lv = fr[fi]; fi += 1; new.append((b, sd, lv, 'frac'))
            if dprev >= 0:                                   # the current structural points are liquidity too, fractal or not
                for sd, arr in ((1, lastHb), (-1, lastLb)):
                    b = int(arr[dprev])
                    if b >= 0 and (sd, b) not in seen_struct: seen_struct.add((sd, b)); new.append((b, sd, hH[b] if sd == 1 else lH[b], 'struct'))
            for b, sd, lv, kind in new:
                k0 = np.searchsorted(T, tH[b] + hour)
                if k0 < k and ((sd == 1 and h[k0:k].max() > lv) or (sd == -1 and l[k0:k].min() < lv)): continue          # already taken
                if any(p['b'] == b and p['side'] == sd for p in pools): continue
                pools.append(dict(level=lv, side=sd, b=b, tb=tH[b], kind=kind, alive=True))
            pools = [p for p in pools if p['alive'] and (T[k] - p['tb']) <= MAX_AGE_H * hour]
        if dprev < 0: continue
        d1 = int(dirH[dprev]); bL = int(lastLb[dprev]); bH = int(lastHb[dprev])
        # ---- sweeps on this bar
        for side in (1, -1):
            hit = [p for p in pools if p['alive'] and p['side'] == side and ((side == 1 and h[k] > p['level']) or (side == -1 and l[k] < p['level']))]
            if not hit: continue
            for p in hit: p['alive'] = False
            tdir = -side; ref = bL if side == -1 else bH
            if d1 != tdir or ref < 0: continue               # only with the 1h trend
            edge = lH[ref] if side == -1 else hH[ref]
            ok = [p for p in hit if p['b'] >= ref and side * (edge - p['level']) >= -1e-9]          # inside the range of the last two structural points
            if not ok: continue
            for p in ok: p['depth'] = pdepth(p, k, dprev)
            # the extreme of the range on the target side (the last high in an uptrend) and the first 5m bar after it
            kS_ = int(np.searchsorted(T, tH[ref])); oth = bH if side == -1 else bL
            if side == -1:
                jx = kS_ + int(np.argmax(h[kS_:k])) if k > kS_ else kS_; xb = int(hpos[jx]); kx = jx + 1
                if oth >= 0 and hH[oth] > h[jx]: xb = oth; kx = int(np.searchsorted(T, tH[oth] + hour))
            else:
                jx = kS_ + int(np.argmin(l[kS_:k])) if k > kS_ else kS_; xb = int(hpos[jx]); kx = jx + 1
                if oth >= 0 and lH[oth] < l[jx]: xb = oth; kx = int(np.searchsorted(T, tH[oth] + hour))
            for p in ok:
                seg = (l[kx:k] if side == -1 else h[kx:k])
                p['corr'] = bool(p['b'] > xb and (len(seg) == 0 or (side == -1 and seg.min() >= p['level'] - 1e-9) or (side == 1 and seg.max() <= p['level'] + 1e-9)))
                p['after'] = bool(p['b'] > xb); p['crown_h'] = int(dprev - p['b']); p['crown_fr'] = int(sum(fr_by_bar[p['b'] + 1:max(p['b'] + 1, dprev - N + 1)]))       # only fractals already confirmed (N candles to their right)
            if corr_only: ok = [p for p in ok if p['corr'] and p['crown_fr'] >= crown_min]
            if pool_depth: ok = [p for p in ok if p['depth'] >= pool_depth or (struct_free and p['b'] == ref)]
            if not ok: continue
            best = max(ok, key=lambda p: side * p['level']); code = 16 | (1 if any(p['b'] == ref for p in ok) else 0)
            fb = best['b']; left = 0
            for j_ in range(fb - 1, max(-1, fb - 241), -1):
                if (side == -1 and lH[j_] <= lH[fb]) or (side == 1 and hH[j_] >= hH[fb]): break
                left += 1
            sweeps.append(dict(k=k, side=side, code=code, ses=session(tk[k] + pd.Timedelta(minutes=BAR)), brk=False, level=float(best['level']), depth=float(best['depth']),
                               cls=('A' if best['corr'] else 'B' if best['after'] else 'C'), h4=hdir('h4', k), news=news_at(int(eU[k]) + BAR * 60, news)))
            cd = idea[tdir]
            if cd is None:
                idea[tdir] = dict(k0=k, kl=k, level=best['level'], tb=best['tb'], code=code, ext=(l[k] if tdir == 1 else h[k]), kext=k, ref=ref, cont=0, nsw=1, left=left, depth=best['depth'], corr=best['corr'], after=best['after'], crown_h=best['crown_h'], crown_fr=best['crown_fr'], dp0=dprev,
                                  appr=bool(dirM[k - 1] == -tdir), hd=d1, rng=bool(rngH[dprev]), sw=sweeps[-1],
                                  pools=[(p['level'], p['tb'], pdepth(p, k, dprev)) for p in pools if p['side'] == side and p['b'] >= ref and side * (edge - p['level']) >= -1e-9] + [(p['level'], p['tb'], p['depth']) for p in ok])
            else:
                cd.update(kl=k, level=best['level'], tb=best['tb'], code=cd['code'] | code, left=left, depth=best['depth'], corr=best['corr'], after=best['after'], crown_h=best['crown_h'], crown_fr=best['crown_fr']); cd['nsw'] += 1
        # ---- ideas: wait for the 5m break
        for tdir in (1, -1):
            cd = idea[tdir]
            if cd is None: continue
            if d1 != tdir or k - cd['k0'] > ttl: idea[tdir] = None; continue
            if tdir * (cd['ext'] - (l[k] if tdir == 1 else h[k])) > 0: cd['ext'] = l[k] if tdir == 1 else h[k]; cd['kext'] = k
            if k == cd['k0']: continue
            if bos[k] == -tdir:
                cd['cont'] += 1
                if cd['cont'] > max_cont: idea[tdir] = None; continue
            if trigger == 'micro':
                fire = False
                if k - cd['k0'] > micro_ttl: idea[tdir] = None; continue
                if k > cd['kext']:
                    fx = f5H if tdir == 1 else f5L; px = h if tdir == 1 else l; rf = None
                    for i_ in range(cd['kext'] - 1, max(cd['kext'] - 37, 1), -1):       # the nearest 5m fractal before the sweep extreme, already confirmed
                        if fx[i_] and i_ + 2 <= k: rf = px[i_]; break
                    if rf is None: rf = (h[max(0, cd['kext'] - 6):cd['kext']].max() if tdir == 1 else l[max(0, cd['kext'] - 6):cd['kext']].min())
                    fire = tdir * (c[k] - rf) > 0
            elif trigger == 'frac':
                fire = False
                if k - cd['k0'] > micro_ttl: idea[tdir] = None; continue
                if k > cd['kext']:
                    fx = f5H if tdir == 1 else f5L; px = h if tdir == 1 else l; pr = promH if tdir == 1 else promL; rf = None
                    for i_ in range(cd['kext'] - 1, max(cd['kext'] - 289, 1), -1):     # the last deep fractal of the approach before the sweep extreme
                        # its depth is measured only with candles known now (the right side is cut at the current bar)
                        if fx[i_] and i_ + f5n <= k and tdir * (px[i_] - cd['ext']) > 0:
                            j_ = i_ + 1; ex_ = px[i_]
                            while j_ <= k and tdir * (px[i_] - px[j_]) >= 0:
                                ex_ = (min(ex_, l[j_]) if tdir == 1 else max(ex_, h[j_])); j_ += 1
                            right = abs(px[i_] - ex_); left = pr[i_] if right >= pr[i_] else right
                            depth = min(right, pr[i_]) if pr[i_] > 0 else right
                            if depth >= prom_atr * A5[i_]: rf = px[i_]; cd['rf_k'] = i_; cd['rf_depth'] = float(depth / A5[i_]); break
                    if rf is not None: fire = tdir * (c[k] - rf) > 0; cd['rf'] = rf
            else:
                fire = choch[k] == tdir
            if fire and (not need_back or tdir * (c[k] - cd['level']) > 0):
                kS = int(np.searchsorted(T, tH[cd['ref']]))                                  # from the structural point on the swept side to now
                if tdir == 1:
                    j = kS + int(np.argmax(h[kS:k + 1])); tps = h[j]; tpt = T[j]
                    if bH >= 0 and hH[bH] > tps: tps = hH[bH]; tpt = tH[bH]
                else:
                    j = kS + int(np.argmin(l[kS:k + 1])); tps = l[j]; tpt = T[j]
                    if bL >= 0 and lH[bL] < tps: tps = lH[bL]; tpt = tH[bL]
                a = A5[k] if A5[k] == A5[k] and A5[k] > 0 else np.nan; tky = tk[k] + pd.Timedelta(minutes=BAR); cd['sw']['brk'] = True
                sside = -tdir; edge_ = lH[cd['ref']] if tdir == 1 else hH[cd['ref']]
                left_liq = [p_['level'] for p_ in pools if p_['alive'] and p_['side'] == sside and sside * (p_['level'] - cd['ext']) > 0]
                beyond = min((abs(x_ - cd['ext']) for x_ in left_liq), default=None)       # nearest unswept 1h level beyond the sweep extreme (against the trade)
                # ---- the move against the trade that carried price to the swept level: from the target extreme to the sweep extreme.
                # Liquidity it left behind = 5m fractals on the target side that are still untouched at the entry.
                kA = int(np.searchsorted(T, np.datetime64(tpt))); kE = cd['kext']; leg = abs(cd['ext'] - tps)
                if tdir == -1:
                    liq = [l[i] for i in range(kA + 1, min(kE, k - 2) + 1) if f5L[i] and l[i + 1:k + 1].min() >= l[i]]; lv_ = sorted(liq + [tps]) + [cd['ext']]
                else:
                    liq = [h[i] for i in range(kA + 1, min(kE, k - 2) + 1) if f5H[i] and h[i + 1:k + 1].max() <= h[i]]; lv_ = sorted(liq + [tps], reverse=True) + [cd['ext']]
                gaps = np.abs(np.diff(lv_)); void = float(gaps[-1]); gmax = float(gaps.max())      # void = from the sweep extreme to the nearest liquidity behind it
                zj = np.where((zk == tdir) & (zb < kE) & (zc <= k))[0]            # last pivot on the target side before the sweep extreme, known at the entry
                cleg = abs(cd['ext'] - zp[zj[-1]]) if len(zj) else leg; cleg_bars = int(kE - zb[zj[-1]]) if len(zj) else int(kE - kA)
                seg = c[kA:kE + 1]                                               # strongest 1-hour move against the trade
                run12 = float(np.max(-tdir * (seg[12:] - seg[:-12]))) if len(seg) > 12 else (float(-tdir * (seg[-1] - seg[0])) if len(seg) > 1 else 0.0)
                imb = False
                for fb_, fs_, lo_, hi_ in fvg:
                    if fs_ != tdir or fb_ > cd['dp0'] or fb_ < cd['ref']: continue
                    if not (lo_ <= cd['ext'] <= hi_): continue
                    k1_ = int(np.searchsorted(T, tH[fb_] + hour))                    # untouched at this depth from its birth to the first sweep
                    seg_ = l[k1_:cd['k0']] if tdir == 1 else h[k1_:cd['k0']]
                    if len(seg_) == 0 or (tdir == 1 and seg_.min() > cd['ext']) or (tdir == -1 and seg_.max() < cd['ext']): imb = True; break
                out.append(dict(k=k, t=pd.Timestamp(T[k]) + pd.Timedelta(minutes=BAR), tky=tky, dir=tdir, ext=cd['ext'], level=cd['level'], kind='frac' + ('+struct' if cd['code'] & 1 else ''),
                                ses=session(tky), h1dir=d1, model='A', rng=cd['rng'], t0=cd['kl'], t_first=cd['k0'], tb=cd['tb'], code=cd['code'], bcode=cd['code'], wick=cd['level'], bkind='frac', tgt=[],
                                tps=float(tps), tpt=pd.Timestamp(tpt), edge=float(lH[cd['ref']] if tdir == 1 else hH[cd['ref']]), edge_t=pd.Timestamp(tH[cd['ref']]), pools=cd['pools'],
                                imp_atr=float(tdir * (c[k] - cd['ext']) / a), body_atr=float(abs(c[k] - o[k]) / a), leg_bars=int(k - cd['kext']), wait_bars=int(k - cd['k0']),
                                cont=int(cd['cont']), nsw=int(cd['nsw']), appr=bool(cd['appr']),
                                leg_pips=float(leg / P['pip']), leg_bars_a=int(kE - kA), n_liq=len(liq), void_pips=float(void / P['pip']), void_frac=float(void / leg) if leg > 0 else 0.0,
                                gap_frac=float(gmax / leg) if leg > 0 else 0.0, run12_atr=float(run12 / a), run12_pips=float(run12 / P['pip']), liq=[float(x_) for x_ in liq],
                                run_h1=float(run12 / AH[dprev]) if AH[dprev] == AH[dprev] and AH[dprev] > 0 else 0.0, speed=float(tdir * (c[k] - cd['ext']) / a / max(1, k - cd['kext'])),
                                news=news_at(int(eU[k]) + BAR * 60, news), cleg_pips=float(cleg / P['pip']), cleg_bars=cleg_bars, fr_left=int(cd['left']), fr_depth=float(cd['depth']), corr=bool(cd['corr']), pool_after=bool(cd['after']), crown_h=int(cd['crown_h']), crown_fr=int(cd['crown_fr']), imb=bool(imb), **{'dir_' + q_: int(hiTF[q_][1][int(np.searchsorted(hiTF[q_][0], T[k] + np.timedelta64(BAR, 'm'), side='right')) - 1]) if int(np.searchsorted(hiTF[q_][0], T[k] + np.timedelta64(BAR, 'm'), side='right')) > 0 else 0 for q_ in ('h4', 'd1')}, beyond_pips=(float(beyond / P['pip']) if beyond is not None else None), n_beyond=len(left_liq), rf=cd.get('rf'), rf_t=(pd.Timestamp(T[cd['rf_k']]) if cd.get('rf_k') is not None else None), rf_depth=cd.get('rf_depth'),
                                cleg_h1=float(cleg / AH[dprev]) if AH[dprev] == AH[dprev] and AH[dprev] > 0 else 0.0))
                idea[tdir] = None
    # ---- what the engine waits for after the last candle (for the live monitor)
    k = n - 1; dprev = int(done[k])                       # 1h bars complete at the close of the last 5m candle
    if dprev >= 0:
        d1 = int(dirH[dprev]); bL = int(lastLb[dprev]); bH = int(lastHb[dprev]); side = -d1 if d1 else 0; ref = (bL if side == -1 else bH) if side else -1
        live = dict(t=pd.Timestamp(T[k]) + pd.Timedelta(minutes=BAR), price=float(c[k]), d1=d1, h4=hdir('h4', k), dday=hdir('d1', k), rng=bool(rngH[dprev]),
                    s_low=(float(lH[bL]), pd.Timestamp(tH[bL])) if bL >= 0 else None, s_high=(float(hH[bH]), pd.Timestamp(tH[bH])) if bH >= 0 else None, levels=[], idea=None, target=None)
        if side and ref >= 0:
            edge = lH[ref] if side == -1 else hH[ref]; kS = int(np.searchsorted(T, tH[ref]))
            if d1 == 1:
                tps = float(h[kS:k + 1].max()); tps = max(tps, float(hH[bH])) if bH >= 0 else tps
            else:
                tps = float(l[kS:k + 1].min()); tps = min(tps, float(lH[bL])) if bL >= 0 else tps
            live['target'] = tps
            # 1h levels of the range that are still untouched, nearest first. A fractal confirmed by the hour that has just closed is not in pools yet: add it
            cand = [p for p in pools if p['alive']] + [dict(level=lv, side=sd, b=b, tb=tH[b], kind='frac', alive=True) for cb, b, sd, lv in fr[fi:] if cb <= dprev]
            for p in cand:
                if p['side'] != side or p['b'] < ref or side * (edge - p['level']) < -1e-9: continue
                k0 = int(np.searchsorted(T, tH[p['b']] + hour))
                if k0 <= k and ((side == 1 and h[k0:k + 1].max() > p['level']) or (side == -1 and l[k0:k + 1].min() < p['level'])): continue
                live['levels'].append(dict(level=float(p['level']), t=pd.Timestamp(p['tb']), depth=pdepth(p, k + 1, dprev), cls=pclass(p, side, ref, k + 1, bL, bH), struct=bool(p['b'] == ref), dist=float(side * (p['level'] - c[k]))))
            live['levels'].sort(key=lambda q: q['dist'])
            cd = idea[d1]
            if cd is not None and k - cd['k0'] <= micro_ttl and trigger == 'frac':
                live['idea'] = dict(t0=pd.Timestamp(T[cd['k0']]) + pd.Timedelta(minutes=BAR), level=float(cd['level']), ext=float(cd['ext']), rf=(float(cd['rf']) if cd.get('rf') is not None else None),
                                    until=pd.Timestamp(T[cd['k0']]) + pd.Timedelta(minutes=BAR * (micro_ttl + 1)), cls=('A' if cd['corr'] else 'B' if cd['after'] else 'C'))
    return out, dict(o=o, h=h, l=l, c=c, spr=spr, sprx=(m5.sprx.values * P['point'] if 'sprx' in m5 else spr), T=T, n=n, P=P, sweeps=sweeps, pair=pair, live=live)


EXTRA = ('imp_atr', 'body_atr', 'leg_bars', 'wait_bars', 'cont', 'nsw', 'appr', 'tps', 'tpt', 'edge', 'edge_t', 'pools', 't_first',
         'leg_pips', 'leg_bars_a', 'n_liq', 'void_pips', 'void_frac', 'gap_frac', 'run12_atr', 'run12_pips', 'liq', 'run_h1', 'speed', 'news', 'cleg_pips', 'cleg_bars', 'cleg_h1', 'fr_left', 'fr_depth', 'corr', 'pool_after', 'crown_h', 'crown_fr', 'imb', 'rf', 'rf_t', 'rf_depth', 'beyond_pips', 'n_beyond', 'dir_h4', 'dir_d1')

def simulate(S, D, entry='mkt', tp='pool', trend_only=None, book=True, min_rr=0.0, news=False, min_speed=0.0, max_run=None, min_left=0, h4=False, cover=None, eod=None, news_exit=False, keep=None, windows=True, ask_stop=False):
    """news / min_speed / max_run: filters of the model 'leg' (no entry in a news window, impulse of the break, strength of the move against the trade)"""
    """-> list of trades (dict) for one entry / target variant, with the book rules: one open trade, one trade per session"""
    h, l, c, spr, T, n, P = D['h'], D['l'], D['c'], D['spr'], D['T'], D['n'], D['P']
    trades = []; busy_until = -1; taken = set(); sprx = D.get('sprx', spr)
    trend_only = TREND_ONLY if trend_only is None else trend_only
    # exits by the clock (marking of 14.12: Nazar does not hold through the night or through red news)
    #   eod       : minutes of the Kyiv day; the trade is closed at the close of the first 5m candle that ends at or after this time (or on a later day)
    #   news_exit : the trade is closed at the close of the last 5m candle that ends NEWS_PAD minutes before a red EUR / USD event
    #   keep      : optional function(setup) -> bool, an extra filter applied before the book rules
    if eod is not None or news_exit:
        if 'mk' not in D:
            tkc = to_kyiv(T) + pd.Timedelta(minutes=BAR); D['mk'] = np.asarray(tkc.hour * 60 + tkc.minute); D['dk'] = np.asarray(tkc.normalize().values)
            D['eU'] = to_utc(T).tz_localize(None).values.astype('datetime64[s]').astype(np.int64) + BAR * 60
        mk_, dk_, eUc = D['mk'], D['dk'], D['eU']; nA = load_news(D.get('pair'))[0]
    for s in S:
        ses = session(s['tky']) if windows else 'any'      # evaluated here, so windows can be changed without rebuilding the setups; windows=False: any time of the day
        if ses is None: continue
        if trend_only and s['model'] != 'A': continue
        if news and s.get('news'): continue
        if min_speed and s.get('speed', 9e9) < min_speed: continue
        if max_run is not None and s.get('run_h1', 0.0) >= max_run: continue
        if min_left and s.get('fr_left', 999) < min_left: continue
        if h4 and s.get('dir_h4', s['dir']) != s['dir']: continue          # rule of 13.12: only with the 4h trend
        if keep is not None and not keep(s): continue
        k = s['k']; d = s['dir']; key = (s['tky'].date(), ses)
        if book and (k <= busy_until or key in taken): continue          # book=False: every setup on its own, for breakdowns
        slB = s['ext'] - d * P['buf']                      # bid level whose touch means the stop (short: ext + buf, long: ext - buf)
        # ---- entry
        if entry == 'mkt':
            ke = k; pe = c[k] + (spr[k] if d == 1 else 0.0)
        else:
            lim = c[k] - d * 0.5 * abs(c[k] - s['ext']); ke = None
            for m in range(k + 1, min(k + 1 + RX_TTL, n)):
                if (d == -1 and h[m] >= slB) or (d == 1 and l[m] <= slB): break                      # idea invalidated before the fill
                if (d == -1 and h[m] >= lim) or (d == 1 and l[m] + spr[m] <= lim): ke = m; break
            if ke is None: continue
            pe = lim
        risk = d * (pe - slB) + (spr[ke] if d == -1 else 0.0)
        if risk <= 0: continue
        # ---- target
        if tp == 'pool':
            cands = [x for x in s['tgt'] if 2.0 <= d * (x - pe) / risk <= 4.0]
            if not cands: continue
            tpP = cands[0]
        elif tp == 'struct':                              # model 'leg': the 1h structural extreme
            tpP = s['tps']
        else:
            tpP = pe + d * float(tp[3:]) * risk
        rr = d * (tpP - pe) / risk
        if rr <= 0 or rr < min_rr: continue
        # cover = (min depth in ATR(1h), max distance in stops): an unswept 1h pool of the range, at least that deep, must sit behind the stop
        # no farther than that many stops from the sweep extreme (test of 13.12). cover_d / cover_dep = the nearest such pool, for the record
        cv = [(-d * (lv - s['ext']), dp) for lv, _, dp in s.get('pools', []) if -d * (lv - s['ext']) > 0 and dp >= (cover[0] if cover else 1.5)]
        cvn = min(cv, default=None)
        if cover and (cvn is None or cvn[0] > cover[1] * risk): continue
        # ---- walk forward
        res = None; kx = None; how = 'time'
        nx = None
        if news_exit:
            j_ = int(np.searchsorted(nA, eUc[ke], side='right')); nx = nA[j_] if j_ < len(nA) else None        # start of the next no-trade window after the entry
        for m in range(ke + 1, min(ke + 1 + MAX_HOLD, n)):
            # ask_stop: a short is stopped by the ask, so the widest spread inside the candle is added (matters for trades held through the rollover)
            sl_hit = (h[m] + (sprx[m] if ask_stop else 0.0) >= slB) if d == -1 else (l[m] <= slB)
            tp_hit = (l[m] + spr[m] <= tpP) if d == -1 else (h[m] >= tpP)
            if sl_hit: res = -1.0; kx = m; how = 'stop'; break
            if tp_hit: res = rr; kx = m; how = 'target'; break
            out_ = None
            if eod is not None and (dk_[m] != dk_[ke] or mk_[m] >= eod): out_ = 'eod'
            if nx is not None and eUc[m] >= nx: out_ = 'news'
            if out_: res = d * (c[m] + (spr[m] if d == -1 else 0.0) - pe) / risk; kx = m; how = out_; break
        if res is None:
            kx = min(ke + MAX_HOLD, n - 1); res = d * (c[kx] - pe) / risk
        res -= P['cost'] / risk
        busy_until = kx; taken.add(key)
        trades.append(dict(t=s['t'], tky=s['tky'], dir=d, model=s['model'], ses=ses, kind=s['kind'], rng=s['rng'], rr=round(rr, 2), r=round(res, 3), risk_pips=round(risk / P['pip'], 1), bars=kx - ke,
                           pe=pe, sl=slB, tp=tpP, level=s['level'], tb=pd.Timestamp(s['tb']), ts=pd.Timestamp(T[s['t0']]), code=s['code'], bcode=s['bcode'], bkind=s['bkind'], wick=s['wick'], ext=s['ext'], h1dir=s['h1dir'], how=how, cover_d=(round(cvn[0] / P['pip'], 1) if cvn else None), cover_dep=(round(cvn[1], 1) if cvn else None), cover_st=(round(cvn[0] / risk, 2) if cvn else None), **{q: s[q] for q in EXTRA if q in s}, te=pd.Timestamp(T[ke]) + pd.Timedelta(minutes=BAR), tx=pd.Timestamp(T[kx]) + pd.Timedelta(minutes=BAR)))
    return trades


def stats(tr):
    if not tr: return dict(n=0)
    r = np.array([x['r'] for x in tr]); eq = np.cumsum(r); dd = (np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()
    w = r[r > 0].sum(); ls = -r[r < 0].sum()
    return dict(n=len(r), wr=(r > 0).mean(), avg=r.mean(), pf=(w / ls if ls > 0 else float('inf')), dd=dd, tot=r.sum())

def fmt(s):
    return '   n=0' if s['n'] == 0 else f"n={s['n']:4d}  WR {s['wr']:4.0%}  avg {s['avg']:+.2f}R  PF {s['pf']:4.2f}  maxDD {s['dd']:4.1f}R  total {s['tot']:+6.1f}R"


if __name__ == '__main__':
    pair = sys.argv[1]
    S, D = setups(pair)
    print(f"{pair}: M5 {pd.Timestamp(D['T'][0]).date()} .. {pd.Timestamp(D['T'][-1]).date()} | sweep ideas with an M5 break: {len(S)} (in a session window: {sum(1 for s in S if s['ses'])})")
    for entry in ('mkt', 'rx50'):
        for tp in ('pool', 'fix2', 'fix3'):
            tr = simulate(S, D, entry, tp)
            print(f'  entry {entry:5s} target {tp:5s} | all  {fmt(stats(tr))}')
            for mdl in ('A', 'B'):
                print(f'                             |  {mdl}   {fmt(stats([x for x in tr if x["model"] == mdl]))}')
