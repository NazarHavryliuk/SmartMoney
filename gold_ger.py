"""Live part of the eight systems (rules are in strat.py): candles, 'Готуйся' / 'Вхід' / 'Відбій' / result messages, switches, ping.
Gold: Deriv public market data (official, no key). GER40: biquote.io (a broker's MT5 feed, no key, with the night hours), moved to the level of Deriv, whose prices stand within
a few points of the user's MT5; each source checks the other. If biquote does not answer, GER40 is read from Deriv alone (09:00-22:30 Kyiv only).
Gold falls back to Twelve Data when Deriv does not answer. BTC and ETH: Deriv, then Binance's public market data, then Coinbase (no keys). The bot never trades: it only writes."""
import os, json, time, io
import numpy as np, pandas as pd
import strat as S, mtf_engine as M

SYS = ('day', 'ath', 'ngt', 'ger', 'wkg', 'wkc', 'ncr', 'eur'); COINS = ('BTC', 'ETH')
CORE = ('day', 'ath', 'ngt', 'ger')                # these share the limit of two open trades; the strong week and the crypto night have places of their own
GERMIN = .1; HALF = dict(ncr=.5, eur=.5)                                # part of /risk used by the system
NAME = dict(day='Золото, денна', ath='Золото біля максимуму', ngt='Золото, ніч', ger='GER40', wkg='Золото, сильний тиждень', wkc='Крипта, сильний тиждень', ncr='Крипта, нічний ривок', eur='EURUSD, хибний пробій', EURUSD='EURUSD, стара (зняття 1h)', GBPUSD='GBPUSD, стара (зняття 1h)', prep='Попередження «Готуйся»', stop2='Не більше 2 стопів на день', minst='GER40: стоп не менше 0,1 денного ходу')
HOURS = dict(day='03–05, 10–14, 15–20, ціль 3R', ath='ціль 5R', ngt='02–05, ціль 8R', ger='10–13, ціль 3R', wkg='02–22, 5R', wkc='BTC і ETH, 02–22, 5R', ncr='BTC і ETH, 02–10, 3R, пів ризику', eur='02–10, 3R, пів ризику', EURUSD='10–14, 15–20', GBPUSD='10–14, 15–20', prep='усі стратегії', stop2='після двох сигнали з позначкою «пропустити»', minst='зазвичай це 25–50 п')
DEFAULT = dict(day=True, ath=True, ngt=True, ger=True, wkg=True, wkc=True, ncr=True, eur=True, EURUSD=True, GBPUSD=True, prep=True, stop2=False, minst=True)
SYM = dict(XAU='frxXAUUSD', GER='OTC_GDAXI', BTC='cryBTCUSD', ETH='cryETHUSD', EUR='frxEURUSD', EURUSD='frxEURUSD', GBPUSD='frxGBPUSD', USDJPY='frxUSDJPY', USDCHF='frxUSDCHF')
URL = 'wss://api.derivws.com/trading/v1/options/ws/public'
FRESH = 25; MAXOPEN = 2; STEP = {60: 'm1', 300: 'm5', 3600: 'h1'}
MINRR = dict(day=2, ger=2, ath=3, ngt=5, wkg=3, wkc=3, ncr=2, eur=2)         # beyond the price where the target is closer than this many stops the entry is late
COL = ['t', 'o', 'h', 'l', 'c']
now_utc = lambda: pd.Timestamp.now(tz='UTC').tz_localize(None)
srv = lambda u: (pd.DatetimeIndex(pd.to_datetime(u)).tz_localize('UTC').tz_convert('America/New_York').tz_localize(None) + pd.Timedelta(hours=7)).as_unit('ns')
ky = lambda t: M.to_kyiv([pd.Timestamp(t)])[0]
HM = lambda t: ky(t).strftime('%H:%M')
mk_of = lambda e: e.get('m') or ('GER' if e['sys'] == 'ger' else 'XAU')          # the instrument of an entry, a warning or an open trade
eid_of = lambda e: f"{e['sys']}{e['typ'][:4]}{e['u']}:{pd.Timestamp(e['t']):%Y%m%d%H%M}" + (e['m'] if e.get('m') in COINS else '')
sw = lambda st: {**DEFAULT, **st.get('sw', {})}

# ---------------------------------------------------------------- sources
class Feed:
    def __init__(s): s.wait = 15; s.ws = None; s.log = {}; s.id = 0
    def note(s, src, t0, err=None):
        q = s.log.setdefault(src, dict(ms=[], ok=0, bad=0, err='')); q['ms'] = (q['ms'] + [int((time.time() - t0) * 1000)])[-60:]
        if err is None: q['ok'] += 1
        else: q['bad'] += 1; q['err'] = str(err)[:120]
    def ask(s, req):
        import websocket
        t0 = time.time(); lim = 0; k = 0
        while True:
            try:
                if s.ws is None: s.ws = websocket.create_connection(URL, timeout=15)
                s.id += 1; s.ws.send(json.dumps(dict(req, req_id=s.id))); end = time.time() + 15
                while time.time() < end:
                    d = json.loads(s.ws.recv())
                    if d.get('req_id') != s.id: continue
                    if d.get('error'): raise ValueError(d['error'].get('code', '') + ': ' + d['error'].get('message', ''))
                    s.note('Deriv', t0); return d
                raise TimeoutError('no answer')
            except ValueError as e:
                s.note('Deriv', t0, e)
                if 'RateLimit' in str(e) and lim < 6: lim += 1; time.sleep(s.wait); continue      # long history: about 12 pages a minute are allowed
                raise
            except Exception as e:                       # a dropped connection: open a new one once
                try: s.ws.close()
                except Exception: pass
                s.ws = None
                if k: s.note('Deriv', t0, repr(e)); raise
                k = 1
    def deriv(s, key, g, start, end=None):
        d = s.ask(dict(ticks_history=SYM[key], style='candles', granularity=g, count=int(min(5000, max(20, ((pd.Timestamp(end) if end is not None else now_utc()) - pd.Timestamp(start)).total_seconds() / g + 5))), start=int(pd.Timestamp(start).timestamp()), end=int(pd.Timestamp(end).timestamp()) if end is not None else 'latest'))
        c = [q for q in d.get('candles') or [] if q['epoch'] % g == 0]     # the first candle of a page may be cut
        if not c: return pd.DataFrame(columns=['u', 'o', 'h', 'l', 'c'])
        return pd.DataFrame(dict(u=pd.to_datetime([q['epoch'] for q in c], unit='s'), **{a: [float(q[b]) for q in c] for a, b in (('o', 'open'), ('h', 'high'), ('l', 'low'), ('c', 'close'))}))
    def tick(s, key):
        """age in seconds of the last quote, and the quote"""
        d = s.ask(dict(ticks_history=SYM[key], style='ticks', count=1, end='latest'))
        if not d['history']['times']: return 1e9, 0.                              # the market is closed
        return time.time() - d['history']['times'][-1], float(d['history']['prices'][-1])
    def ticks(s, key, start, end):
        d = s.ask(dict(ticks_history=SYM[key], style='ticks', count=5000, start=int(pd.Timestamp(start).timestamp()), end=int(pd.Timestamp(end).timestamp())))['history']
        return np.array(d['times'], float), np.array(d['prices'], float)
    def biq(s, g, n):
        """GER40 of biquote.io, mid prices, UTC. It keeps about a day of 5m and a week of 1h candles"""
        import requests
        t0 = time.time()
        try:
            q = requests.get('https://biquote.io/api/DE30/ohlc', params=dict(interval={300: '5m', 3600: '1h'}[g], limit=n), timeout=15)
            if q.status_code != 200: raise RuntimeError(f'{q.status_code} {q.text[:80]}')
            b = q.json()['bars']; assert len(b), 'no candles'
        except Exception as e: s.note('biquote', t0, repr(e)); raise
        s.note('biquote', t0); d = pd.DataFrame(dict(u=pd.to_datetime([x['openTime'] for x in b], utc=True).tz_localize(None), **{a: [float(x[k]) for x in b] for a, k in (('o', 'open'), ('h', 'high'), ('l', 'low'), ('c', 'close'))}))
        return d.sort_values('u').drop_duplicates('u').reset_index(drop=True)
    def oanda(s, g, start, end=None):
        import requests
        t0 = time.time(); p = dict(granularity={300: 'M5', 60: 'M1', 3600: 'H1'}[g], price='B'); f = lambda t: pd.Timestamp(t).strftime('%Y-%m-%dT%H:%M:%SZ')
        if end is not None: p.update(to=f(end), count=5000)
        elif now_utc() - pd.Timestamp(start) < pd.Timedelta(days=15): p.update({'from': f(start)})
        else: p.update(count=5000)
        try:
            r = requests.get(os.environ.get('OANDA_URL', 'https://api-fxpractice.oanda.com') + '/v3/instruments/DE30_EUR/candles', params=p, headers={'Authorization': 'Bearer ' + os.environ['OANDA_TOKEN']}, timeout=20)
            if r.status_code != 200: raise RuntimeError(f'{r.status_code} {r.text[:80]}')
            c = r.json()['candles']; s.note('OANDA', t0)
        except Exception as e: s.note('OANDA', t0, repr(e)); raise
        return pd.DataFrame(dict(u=pd.to_datetime([q['time'][:19] for q in c]), **{a: [float(q['bid'][a]) for q in c] for a in 'ohlc'}))
    def twelve(s, g, start, end=None, symbol='XAU/USD'):
        import requests
        t0 = time.time(); p = dict(symbol=symbol, interval={300: '5min', 60: '1min', 3600: '1h'}[g], outputsize=5000 if now_utc() - pd.Timestamp(start) > pd.Timedelta(hours=8) else 120, timezone='UTC', order='ASC', apikey=os.environ.get('TWELVE_KEY', ''))
        if end is not None: p['end_date'] = pd.Timestamp(end).strftime('%Y-%m-%d %H:%M:%S')
        j = requests.get('https://api.twelvedata.com/time_series', params=p, timeout=30).json()
        if 'values' not in j: s.note('Twelve Data', t0, j.get('message')); raise RuntimeError(f'Twelve Data {symbol}: ' + str(j.get('message'))[:120])
        s.note('Twelve Data', t0); d = pd.DataFrame(j['values']); return pd.DataFrame(dict(u=pd.to_datetime(d['datetime']), o=d.open.astype(float), h=d.high.astype(float), l=d.low.astype(float), c=d.close.astype(float)))

    def binance(s, key, g, start, end=None):
        import requests
        t0 = time.time(); ms = lambda t: int(pd.Timestamp(t).timestamp() * 1000); a, z, out = ms(start), ms(end if end is not None else now_utc()), []
        try:
            while a < z and len(out) < 12000:
                q = requests.get('https://data-api.binance.vision/api/v3/klines', params=dict(symbol=key + 'USDT', interval={60: '1m', 300: '5m', 3600: '1h'}[g], startTime=a, endTime=z, limit=1000), timeout=15)
                if q.status_code != 200: raise RuntimeError(f'{q.status_code} {q.text[:80]}')
                q = q.json(); out += q
                if len(q) < 1000: break
                a = q[-1][0] + g * 1000
            assert out, 'no candles'
        except Exception as e: s.note('Binance', t0, repr(e)); raise
        s.note('Binance', t0); return pd.DataFrame(dict(u=pd.to_datetime([q[0] for q in out], unit='ms'), **{a: [float(q[k]) for q in out] for a, k in zip('ohlc', (1, 2, 3, 4))}))
    def coinbase(s, key, g, start, end=None):
        import requests
        t0 = time.time(); a, z, out = pd.Timestamp(start), pd.Timestamp(end if end is not None else now_utc()), []
        try:
            while a < z and len(out) < 12000:
                b = min(z, a + pd.Timedelta(seconds=g * 299)); q = requests.get(f'https://api.exchange.coinbase.com/products/{key}-USD/candles', params=dict(granularity=g, start=a.isoformat(), end=b.isoformat()), headers={'User-Agent': 'monitor'}, timeout=15)
                if q.status_code != 200: raise RuntimeError(f'{q.status_code} {q.text[:80]}')
                out += q.json(); a = b + pd.Timedelta(seconds=g)
                if a < z: time.sleep(.15)
            assert out, 'no candles'
        except Exception as e: s.note('Coinbase', t0, repr(e)); raise
        s.note('Coinbase', t0); d = pd.DataFrame(dict(u=pd.to_datetime([q[0] for q in out], unit='s'), o=[float(q[3]) for q in out], h=[float(q[2]) for q in out], l=[float(q[1]) for q in out], c=[float(q[4]) for q in out])); return d.sort_values('u').drop_duplicates('u').reset_index(drop=True)

def clean(t, p, thr, now):
    """wrong quotes of the source: the price jumps away in ONE tick and comes back in ONE tick within 3 minutes (28.12.2026 12:01: GER40 -85 points for 35 seconds,
    no other broker had it). A real move passes through the prices between. -> (mask of good ticks, a jump is still open)"""
    ok = np.ones(len(p), bool); i = 1; hold = False
    while i < len(p):
        a = p[i - 1]; st = p[i] - a
        if abs(st) > thr and t[i] - t[i - 1] <= 30:
            j = i + 1; back = -1
            while j < len(p) and t[j] - t[i] <= 180:
                if abs(p[j] - p[j - 1]) > .7 * thr and (p[j] - p[j - 1]) * st < 0 and abs(p[j] - a) < .5 * thr: back = j; break
                j += 1
            if back > 0: ok[i:back] = False; i = back + 1; continue
            if now - t[i] <= 180: ok[i:] = False; hold = True; break       # too early to know: wait up to 3 minutes
        i += 1
    return ok, hold

def ger_src(): return 'Deriv'

class GG:
    DAYS = {('XAU', 300): 75, ('XAU', 3600): 330, ('GER', 300): 50, ('XAU', 60): 3.6, ('BTC', 300): 32, ('BTC', 3600): 140, ('ETH', 300): 32, ('ETH', 3600): 140, ('EUR', 300): 45}
    def __init__(s, store, feed=None, now=now_utc, pause=5.5):
        s.store, s.f, s.now, s.pause = store, feed or Feed(), now, pause; s.mem = {}; s.x = {}; s.info = {}; s.boot = time.time(); s.src = {'XAU': 'Deriv', 'GER': ger_src(), 'BTC': 'Deriv', 'ETH': 'Deriv', 'EUR': 'Deriv'}; s.ring = None; s.twe = 0; s.slot = {}; s.keep_ = ('XAU', 'GER', 'EUR') + COINS; s.tw = 0; s.fix = {}; s.bad = {}; s.why = ''; s.off = None
    # ---- candles
    def path(s, key, g): return os.path.join(s.store, f"{key}_{STEP[g]}_{'Deriv' if key == 'GER' else 'x'}.csv")
    def page(s, key, g, start, end=None):
        if key == 'GER' and s.src['GER'] == 'OANDA': return s.f.oanda(g, start, end)
        if key in COINS:                                                       # one source for the whole load: a mix of sources would leave steps in the price
            last = None
            for nm, fn in (('Deriv', lambda: s.f.deriv(key, g, start, end)), ('Binance', lambda: s.f.binance(key, g, start, end)), ('Coinbase', lambda: s.f.coinbase(key, g, start, end))):
                try:
                    r = fn()
                    if not len(r): raise RuntimeError(nm + ': no candles')
                    s.src[key] = nm; return r
                except Exception as e: last = e
            raise last
        try:
            r = s.f.deriv(key, g, start, end)
            if key in ('XAU', 'EUR'): s.src[key] = 'Deriv'
            return r
        except Exception:
            if key == 'EUR' and os.environ.get('TWELVE_KEY') and (end is not None or time.time() - s.twe > 280): s.twe = time.time(); r = s.f.twelve(g, start, end, 'EUR/USD'); s.src['EUR'] = 'Twelve Data'; return r
            if key != 'XAU' or not os.environ.get('TWELVE_KEY') or (g != 300 and end is None and time.time() - s.tw < 50): raise
            if time.time() - s.tw < (0 if end is not None else 280) and g == 300: raise            # the free plan has 800 requests a day
            s.tw = time.time(); r = s.f.twelve(g, start, end); s.src['XAU'] = 'Twelve Data'; return r
    def pic(s, e, prep=False):
        """the picture of a warning, an entry or an open trade on 1m candles; 5m when the 1m ones cannot be had or do not agree with the price of the strategy"""
        m = mk_of(e); x = s.x.get(m)
        if x is None: return None
        q = None
        try:
            now = s.now(); a = now - pd.Timedelta(minutes=150)
            if not prep and e.get('t') is not None: a = max(min(a, pd.Timestamp(M.to_utc([pd.Timestamp(e['t'])])[0]).tz_localize(None) - pd.Timedelta(minutes=60)), now - pd.Timedelta(minutes=300))
            d = s.page(m, 60, a); d = d[d.u >= a]
            if len(d) >= 30 and (now - d.u.iloc[-1]).total_seconds() < 400 and abs(d.c.iloc[-1] - x.price) < .12 * x.A[-1]: q = d.rename(columns={'u': 't'}).reset_index(drop=True); q['t'] = srv(d.u.values)
        except Exception as er: print('1m:', repr(er)[:120])
        return picture(e, x, prep, q)
    def now_pics(s, st):
        """[(text, picture)] for every open trade and every warning that is still waiting"""
        out = []
        for o in st.get('open', []):
            x = s.x.get(o['m'])
            if x is None: continue
            d = abs(o['E'] - o['S']); r = o['u'] * (x.price - o['E']) / d; y = o['sys']
            out.append((f"📊 {title(o)}, відкрита о {o['hm']}\nВхід {P(y, o['E'], o['m'])}, стоп {P(y, o['S'], o['m'])}, ціль {P(y, o['T'], o['m'])}\nЦіна {P(y, x.price, o['m'])}, зараз {r:+.1f}R", s.pic(dict(o, d=d))))
        for p in st.get('prep', {}).values():
            x = s.x.get(p['m']); y = p['sys']
            if x is None or p.get('E') is None or p.get('d') is None: continue
            out.append((f"📊 {title(p)}, входу ще немає\nОрієнтовно вхід {P(y, p['E'], p['m'])}, стоп {P(y, p['E'] - p['u'] * p['d'], p['m'])}, ціль {P(y, p['E'] + p['u'] * S.RR[y] * p['d'], p['m'])}\nЦіна {P(y, x.price, p['m'])}", s.pic(p, True)))
        return out
    def candles(s, key, g, days=None):
        """stored candles + the newest ones; missing history is loaded page by page. Server clock, the last candle may be forming"""
        days = days or s.DAYS[key, g]; now = s.now(); start = now - pd.Timedelta(days=days); f = s.path(key, g); d = s.mem.get((key, g))
        if d is None:
            d = pd.read_csv(f, parse_dates=['u']) if g != 60 and key in s.keep_ and os.path.exists(f) else pd.DataFrame(columns=['u', 'o', 'h', 'l', 'c'])
        hole = len(d) == 0 or d.u.iloc[0] > start + pd.Timedelta(days=5) and not getattr(s, 'short_' + key + str(g), False)
        a = d.u.iloc[-1] - pd.Timedelta(seconds=3 * g) if len(d) and not hole else start
        new = s.page(key, g, a); 
        if len(new):
            n = 0
            while new.u.iloc[0] > a + pd.Timedelta(days=0 if a != start else 4 if days > 20 else 2.6, seconds=2 * g) and n < 45:
                time.sleep(s.pause); more = s.page(key, g, a, new.u.iloc[0] - pd.Timedelta(seconds=1)); more = more[more.u < new.u.iloc[0]]; n += 1
                if not len(more): break
                new = pd.concat([more, new], ignore_index=True)
            if a == start and new.u.iloc[0] > start + pd.Timedelta(days=5): setattr(s, 'short_' + key + str(g), True)      # the source has no older candles: do not ask again
            d = pd.concat([d[d.u < new.u.iloc[0]], new], ignore_index=True) if len(d) else new
        d = d[d.u >= start - pd.Timedelta(days=5)]; t = srv(d.u.values); ok = np.asarray(t.dayofweek < 5) | (key in COINS); d = d[ok].reset_index(drop=True); s.mem[key, g] = d
        if hole and g != 60 and key in s.keep_: s.save()                        # a stopped job must not load it again
        r = d.rename(columns={'u': 't'}); r['t'] = srv(d.u.values); return r
    def save(s):
        os.makedirs(s.store, exist_ok=True)
        for (k, g), d in s.mem.items():
            if g != 60 and k in s.keep_: d.to_csv(s.path(k, g), index=False)
            elif k == 'GERb': d.to_csv(os.path.join(s.store, f'GERb_{STEP[g]}.csv'), index=False)
    def fixed(s, key, g, d):
        """puts the repaired candles over the ones of the source"""
        fx = s.fix.get(key, {})
        if not fx or key == 'GER' and s.src['GER'] != 'Deriv' or not len(d): return d
        d = d.copy(); T = d.t.astype(str).values
        for i in range(max(0, len(d) - 1500), len(d)):
            q = fx.get(f'{g}|{T[i]}')
            if q: d.loc[d.index[i], ['o', 'h', 'l', 'c']] = q
        return d
    def repair(s, key, x):
        """looks at the ticks of the wide 5m candles of the last 4 hours and rebuilds a candle that holds wrong quotes. -> True when something changed"""
        if s.src[key] != 'Deriv' or not hasattr(s.f, 'ticks'): return False
        A = x.A[-1]; d = x.all.tail(48); u = s.mem[key, 300].u.tail(48).values; now = s.now(); fx = s.fix.setdefault(key, {}); done = s.fix.setdefault('ok', []); ch = False; n = 0
        if not np.isfinite(A) or len(u) != len(d): return False
        for q, t0, h, l in zip(u, d.t, d.h.values, d.l.values):
            q = pd.Timestamp(q); nm = f'{key}{q}'
            if h - l <= .08 * A or nm in done or n >= 6: continue
            n += 1; tt, p = s.f.ticks(key, q - pd.Timedelta(seconds=60), min(now, q + pd.Timedelta(minutes=8))); e = q.timestamp()
            if len(p) < 5: continue
            ok, hold = clean(tt, p, .08 * A, pd.Timestamp(now).timestamp())
            if now > q + pd.Timedelta(minutes=8): done.append(nm); del done[:-400]
            w = (tt >= e) & (tt < e + 300)
            if (w & ~ok).any():
                for g in (300, 60):
                    for z in range(0, 300, g):
                        v = p[ok & (tt >= e + z) & (tt < e + z + g)]; k = f"{g}|{t0 + pd.Timedelta(seconds=z)}"
                        if not len(v): prev = p[ok & (tt < e + z)]; v = prev[-1:]
                        if len(v): b = [float(v[0]), float(v.max()), float(v.min()), float(v[-1])]; ch |= fx.get(k) != b; fx[k] = b
                s.bad[key] = (t0, hold)
            elif any(f"{g}|{t0 + pd.Timedelta(seconds=z)}" in fx for g in (300, 60) for z in range(0, 300, g)):          # the jump was real after all
                for g in (300, 60):
                    for z in range(0, 300, g): fx.pop(f"{g}|{t0 + pd.Timedelta(seconds=z)}", None)
                ch = True
        for k in list(fx)[:-400]: fx.pop(k)
        return ch
    def keep(s, g):
        """stored + new candles of biquote"""
        k = ('GERb', g); f = os.path.join(s.store, f'GERb_{STEP[g]}.csv'); d = s.mem.get(k)
        if d is None: d = pd.read_csv(f, parse_dates=['u']) if os.path.exists(f) else pd.DataFrame(columns=['u', 'o', 'h', 'l', 'c'])
        gap = (s.now() - d.u.iloc[-1]).total_seconds() / g if len(d) else 1e9; new = s.f.biq(g, 1000 if gap > 15 else 20)
        d = pd.concat([d[d.u < new.u.iloc[0]], new], ignore_index=True) if len(d) else new; d = d[d.u >= s.now() - pd.Timedelta(days=60)].reset_index(drop=True); s.mem[k] = d; return d
    def ger_view(s):
        """GER40 from two sources: night, 4h flow and the day range from biquote, older days from Deriv"""
        try: dv = s.candles('GER', 300)
        except Exception:
            dv = None
            if s.mem.get(('GER', 300)) is None: raise
            dv = s.mem['GER', 300].rename(columns={'u': 't'}); dv['t'] = srv(s.mem['GER', 300].u.values)
        try:
            try: b5 = s.keep(300)
            except Exception:                                                  # one failed request is not an outage: the stored candles are good for 10 minutes
                b5 = s.mem.get(('GERb', 300))
                if b5 is None or not len(b5): raise
            f = f'{s.now():%Y%m%d%H}'
            if s.info.get('b1') != f:
                try: s.keep(3600); s.info['b1'] = f
                except Exception:
                    if s.mem.get(('GERb', 3600)) is None: raise
            b1 = s.mem['GERb', 3600]; age = (s.now() - b5.u.iloc[-1]).total_seconds() / 60
            if age > 12: raise RuntimeError(f'biquote is {age:.0f} min late')
        except Exception as e:
            s.src['GER'] = 'Deriv'; s.why = repr(e)[:100]; d = s.fixed('GER', 300, dv); x = s.ctx('GER', d)
            try:
                if s.repair('GER', x): x = s.ctx('GER', s.fixed('GER', 300, dv))
            except Exception as e: s.f.note('Deriv', time.time(), 'тики: ' + repr(e)[:80])
            q = s.fix.get('flow')                                              # the 4h flow and the day range known from the full candles are better than those of the day hours
            if q and 0 <= (x.t[-1] - np.datetime64(q[0])) / S.H < 12:
                w = x.t > np.datetime64(q[0]); f4 = S.flow4(x); x.F4 = np.where(w | (x.t >= np.datetime64(q[0]) - np.timedelta64(4, 'h')), q[1], f4); x.A = np.where(x.t >= np.datetime64(q[0]) - np.timedelta64(12, 'h'), q[2], x.A)
            return x
        s.src['GER'] = 'biquote'
        def mv(d):
            q = d.rename(columns={'u': 't'}); t = srv(d.u.values); q['t'] = t; return q[np.asarray(t.dayofweek < 5)].reset_index(drop=True)
        b5, b1 = mv(b5), mv(b1); m = b5[['t', 'c']].merge(dv[['t', 'c']], on='t').tail(60)
        if len(m) >= 6: s.off = float((m.c_x - m.c_y).median())
        off = s.off or 0.
        for q in (b5, b1): q[['o', 'h', 'l', 'c']] -= off
        a5, a1 = b5.t.iloc[0], b1.t.iloc[0]; d = pd.concat([dv[dv.t < a5], b5], ignore_index=True)[['t', 'o', 'h', 'l', 'c']]
        x = s.ctx('GER', d); A = float(np.nanmean((day_ := S.day_range(dv, 5, 140) * 1.09).tail(20)))
        # a wrong quote in one of the sources: when they differ by more than 0.06 of the day range, the less extreme one counts
        z = d[d.t >= d.t.iloc[-1] - pd.Timedelta(hours=14)].reset_index().merge(dv, on='t', suffixes=('', '_v'))
        for i, h, l, c, hv, lv, cv in z[['index', 'h', 'l', 'c', 'h_v', 'l_v', 'c_v']].values:
            i = int(i)
            if lv - l > .06 * A: d.loc[i, 'l'] = min(lv, d.o[i], max(c, lv))
            if h - hv > .06 * A: d.loc[i, 'h'] = max(hv, d.o[i], min(c, hv))
            if abs(c - cv) > .06 * A: d.loc[i, 'c'] = min(max(c, d.l[i]), d.h[i])
        x = s.ctx('GER', d); rh = S.day_range(b1, 60, 11); r_ = pd.concat([day_[~day_.index.isin(rh.index)], rh]).sort_index(); r_ = r_.rolling(20, min_periods=12).mean()
        i = np.searchsorted(r_.index.values.astype('datetime64[ns]'), x.dk) - 1; x.A = np.where(i >= 0, r_.values[np.maximum(i, 0)], np.nan)
        y = type('F', (), {})(); y.d = pd.concat([dv[dv.t < a1], b1[b1.t < a5], b5], ignore_index=True)[['t', 'o', 'h', 'l', 'c']]
        if len(x.d) < len(x.all): y.d = y.d.iloc[:-1]
        y.t = y.d.t.values.astype('datetime64[ns]'); y.n = len(y.d); x.F4 = S.flow4(y)[np.maximum(np.searchsorted(y.t, x.t, side='right') - 1, 0)]
        s.fix['flow'] = [str(x.t[-1]), float(x.F4[-1]), float(x.A[-1])]; return x
    def view(s, key, h1=None):
        if key == 'GER': return s.ger_view()
        d = s.candles(key, 300); x = s.ctx(key, s.fixed(key, 300, d), h1)
        if key in COINS: return x
        try:
            if s.repair(key, x): x = s.ctx(key, s.fixed(key, 300, d), h1)
        except Exception as e: s.f.note('Deriv', time.time(), 'тики: ' + repr(e)[:80])
        return x
    def ctx(s, key, m5, h1=None):
        t = srv([s.now()])[0]; closed = m5.t.iloc[-1] + pd.Timedelta(minutes=5) <= t; x = S.Ctx(m5, h1, closed=closed)
        if key == 'GER' and s.src['GER'] == 'Deriv': x.A = x.A * 1.09                        # the day range without the night is 8-9% smaller
        x.age = (t - m5.t.iloc[-1]).total_seconds() / 60 - 5; s.x[key] = x; return x
    def coins(s, on, st, since, now, err):
        """BTC and ETH: once per 5m candle"""
        E, P_ = [], []; slot = int((pd.Timestamp(now) - pd.Timestamp('2020-01-01')).total_seconds() - 5) // 300
        for m in COINS:
            if not (on['wkc'] or on['ncr'] or any(mk_of(o) == m for o in st.get('open', []))): continue
            try:
                if s.slot.get(m) != slot or s.x.get(m) is None:
                    h = f'{now:%Y%m%d%H}'
                    if s.mem.get((m, 3600)) is None or s.info.get('h' + m) != h: s.info['c' + m] = s.candles(m, 3600); s.info['h' + m] = h
                    s.view(m, s.info['c' + m]); s.slot[m] = slot
                x = s.x[m]
                if on['wkc']: E += S.strong_week(x, since, m, 'wkc'); P_ += S.strong_week_prep(x, m, 'wkc')
                if on['ncr']: E += S.crypto_night(x, since, m); P_ += S.crypto_night_prep(x, m)
            except Exception as e: err.append(f'{m}: ' + repr(e)[:160])
        return E, P_
    # ---- one check
    def scan(s, st):
        """-> entries, zones to announce. Every instrument is on its own: a failure of one source does not stop the other"""
        s.fix = st.setdefault('fix', {}); s.bad = {}; on = sw(st); E, Pz, dead, err = [], [], {}, []; now = s.now(); k = pd.Timestamp(now).tz_localize('UTC').tz_convert('Europe/Kiev'); hm = k.hour * 60 + k.minute; since = np.datetime64(srv([now - pd.Timedelta(hours=22)])[0].to_datetime64(), 'ns')
        if on['ger'] and (540 <= hm <= 1330) or any(o['m'] == 'GER' for o in st.get('open', [])):
            try:
                x = s.view('GER')
                e, today = S.ger(x, since); E += e; Pz += S.ger_prep(x, today); s.info['ger'] = today
            except Exception as e: err.append('GER40: ' + repr(e)[:160])
        if on['day'] or on['ath'] or on['ngt'] or on['wkg'] or any(o['m'] == 'XAU' for o in st.get('open', [])):
            try:
                if s.mem.get(('XAU', 3600)) is None or s.info.get('h1') != f'{now:%Y%m%d%H}': s.h1 = s.candles('XAU', 3600); s.info['h1'] = f'{now:%Y%m%d%H}'
                x = s.view('XAU', s.h1)
                if on['day']: e, K, F = S.day(x, since); E += e; Pz += S.day_prep(x, K, F); s.info['day'] = (K, F)
                if on['ath']: e, Z, q = S.ath(x, since); E += e; Pz += S.ath_prep(x, Z); s.info['ath'] = q
                if on['wkg']: E += S.strong_week(x, since, 'XAU', 'wkg'); Pz += S.strong_week_prep(x, 'XAU', 'wkg')
                if on['ngt'] and 110 <= hm <= 302:
                    fx = {p: s.candles(p, 300, 12) for p in ('EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF')} if s.info.get('fxt', '') != f'{now:%Y%m%d%H}{now.minute // 30}' else s.info['fx']
                    s.info['fx'] = fx; s.info['fxt'] = f'{now:%Y%m%d%H}{now.minute // 30}'; m1 = s.fixed('XAU', 60, s.candles('XAU', 60)); t = srv([now])[0]; m1 = m1[m1.t + pd.Timedelta(minutes=1) <= t].tail(720)
                    LV = {tf: S.levels(x.mix, tf) for tf in ('1h', '4h', '1D')}; E += S.night(x, m1, fx, since, LV); Pz += S.night_prep(x, LV['4h'], fx)
            except Exception as e: err.append('Золото: ' + repr(e)[:160])
        if on['eur'] or any(o['m'] == 'EUR' for o in st.get('open', [])):       # once per 5m candle
            try:
                slot = int((pd.Timestamp(now) - pd.Timestamp('2020-01-01')).total_seconds() - 5) // 300
                if s.slot.get('EUR') != slot or s.x.get('EUR') is None: s.view('EUR'); s.slot['EUR'] = slot
                if on['eur'] and 115 <= hm <= 630: E += S.eur(s.x['EUR'], since); Pz += S.eur_prep(s.x['EUR'])
            except Exception as e: err.append('EURUSD: ' + repr(e)[:160])
        a, b = s.coins(on, st, since, now, err); E += a; Pz += b
        return [e for e in E if on[e['sys']]], [p for p in Pz if on[p['sys']]], err
    def exits(s, st, say, today):
        for o in list(st.get('open', [])):                                                     # the open ones: stop or target
            x = s.x.get(o['m'])
            if x is None: continue
            d = x.all; w = d[d.t >= pd.Timestamp(o['from'])]
            ask = S.SPREAD[o['m']] if o['u'] < 0 else 0                        # a sale is closed by the ask price
            for t, h, l in zip(w.t, w.h.values + ask, w.l.values + ask):
                stop = l <= o['S'] if o['u'] > 0 else h >= o['S']; tg = h >= o['T'] if o['u'] > 0 else l <= o['T']
                if not (stop or tg): continue
                st['open'].remove(o); r = -1 if stop else S.RR[o['sys']]
                if stop: st.setdefault('stops', {})[today] = st.get('stops', {}).get(today, 0) + 1
                st['hist'] = (st.get('hist', []) + [dict(sys=o['sys'], t=o['t'], x=str(t), r=r)])[-300:]
                say(f"{'🛑' if stop else '🏁'} {title(o)} від {o['hm']}: {'стоп, −1R' if stop else f'ціль, +{r}R'}" + ('\nСьогодні вже 2 стопи.' if stop and st['stops'][today] == 2 and sw(st)['stop2'] else ''), None, None, False); break
    def follow(s, st, send):
        """nights and weekends: only the open trades on BTC and ETH, the coins never close"""
        if not any(mk_of(o) in COINS for o in st.get('open', [])): return []
        S.SPREAD.update(st.get('spread', {})); err = []; now = s.now(); on = dict(wkc=False, ncr=False); s.coins(on, st, np.datetime64(srv([now])[0].to_datetime64(), 'ns'), now, err)
        s.exits(st, (lambda *a, **k: None) if st.get('paused') else send, f'{ky(srv([now])[0]):%Y%m%d}'); return err
    def wakes(s, st, say, today):
        """tells once a day that a rare system has woken up"""
        old = st.setdefault('act', {}); on = sw(st)
        for k, a, txt in awake(s):
            if not on[k.split(':')[0]]: continue
            if a and old.get(k) is False and st.setdefault('told', {}).get(k) != today: st['told'][k] = today; say('📡 Прокинулась стратегія: ' + txt, None, None, True)
            old[k] = bool(a)
    def check(s, st, send):
        """send(text, png, markup, quiet)"""
        S.SPREAD.update(st.get('spread', {})); T0 = time.time(); on = sw(st); E, Pz, err = s.scan(st); now = srv([s.now()])[0]; quiet = bool(st.get('paused')); sent = st.setdefault('sent', []); op = st.setdefault('open', []); pr = st.setdefault('prep', {}); today = f'{ky(now):%Y%m%d}'
        say = (lambda *a, **k: None) if quiet else send
        alive = {eid_of(e) for e in E}
        for key, (t0, hold) in s.bad.items():
            for o in list(op):
                if o['m'] == key and t0 <= pd.Timestamp(o['t']) <= t0 + pd.Timedelta(minutes=40) and o['id'] not in alive:
                    op.remove(o); st.pop('gday', None); say(f"↩️ Скасовано: {title(o)} від {o['hm']}. Сигнал з'явився через хибне котирування джерела, на ринку такої ціни не було. Якщо ти вже відкрив цю угоду, перевір її в MT5 сам.", None, None, False)
            for q in [q for q in sent if q.startswith('P' + today) and (q[len(today) + 1] == 'g') == (key == 'GER')]:           # a true touch later must be announced again
                if q[1:] in pr and mk_of(pr[q[1:]]) == key and q[1:] not in {f"{today}{p['id']}" for p in Pz}: sent.remove(q)
        if s.src['GER'] == 'biquote' and on['ger'] and s.x.get('GER') is not None and not any(q.startswith('GER40') for q in err):      # a GER40 entry given by the weaker source: the main one must know it too
            for o in list(op):
                if o['sys'] == 'ger' and o.get('src') != 'biquote' and f"{ky(o['t']):%Y%m%d}" == today and not any(e['sys'] == 'ger' and abs((pd.Timestamp(e['t']) - pd.Timestamp(o['t'])).total_seconds()) <= 2400 for e in E):
                    op.remove(o); st.pop('gday', None); say(f"↩️ Скасовано: {title(o)} від {o['hm']}. На повних котируваннях цього сигналу немає, я прибрав його з обліку. Якщо ти відкрив цю угоду, перевір її в MT5 сам.", None, None, False)
        s.exits(st, say, today)
        s.wakes(st, say, today)
        for e in E:
            step = 1 if e['sys'] == 'ngt' else 0 if e.get('typ') == 'A' else 5; tc = pd.Timestamp(e['t']) + pd.Timedelta(minutes=step); eid = eid_of(e)
            if eid in sent: continue
            if e['sys'] == 'ger' and st.get('gday') == f'{ky(tc):%Y%m%d}': sent.append(eid); continue
            if e['sys'] == 'ngt' and any(abs((tc - pd.Timestamp(q)).total_seconds()) < 1800 for q in [st.get('lastn', '2000-01-01')]): continue
            if e['sys'] in ('ath', 'wkg', 'wkc', 'eur') and any(o['sys'] == e['sys'] for o in op) or e['sys'] == 'ncr' and any(o['sys'] == 'ncr' and o['m'] == e['m'] for o in op): sent.append(eid); continue
            late = (now - tc).total_seconds() / 60 - (5 if e.get('typ') == 'A' else 0); sent.append(eid)
            if late > FRESH: continue
            e['m'] = mk_of(e); x = s.x[e['m']]; small = e['sys'] == 'ger' and on['minst'] and e['d'] < GERMIN * e['A']; e['d'], e['why'] = (GERMIN * e['A'], e['why'] + '. Стоп збільшено до мінімального') if small else (e['d'], e['why']); u, d = e['u'], e['d']; e['S'] = e['E'] - u * d; e['T'] = e['E'] + u * S.RR[e['sys']] * d; skip = ''
            if e['sys'] in CORE and sum(o['sys'] in CORE for o in op) >= MAXOPEN: skip = 'вже відкрито 2 угоди'
            elif on['stop2'] and st.get('stops', {}).get(today, 0) >= 2: skip = 'сьогодні вже 2 стопи'
            for k in [k for k, p in pr.items() if p['sys'] == e['sys'] and mk_of(p) == e['m']]: pr.pop(k)
            if e['sys'] == 'ngt': st['lastn'] = str(tc)
            if e['sys'] == 'ger': st['gday'] = f'{ky(tc):%Y%m%d}'
            mk = None
            if not skip:
                fr = tc if step else tc + pd.Timedelta(minutes=5); fr = fr.ceil('5min') if e['sys'] == 'ngt' else fr
                op.append(dict(id=eid, src=s.src[e['m']], sys=e['sys'], m=e['m'], u=u, E=e['E'], S=e['S'], T=e['T'], t=str(tc), hm=HM(now if e.get('typ') == 'A' else tc), **{'from': str(fr)})); mk = dict(inline_keyboard=[[dict(text='Не брав цю угоду', callback_data='no:' + eid)]])
            say(entry_text(e, x, late, skip, st, s), s.pic(e), mk, False)
            if s.ring and not quiet and not skip and not past(e, x):
                try: s.ring(st, e['sys'], f"Сигнал на вхід. {title(e)}")
                except Exception as er: err.append('Дзвінок: ' + repr(er)[:120])
        cur = {f"{today}{p['id']}": p for p in Pz}
        for k, p in list(pr.items()):                                          # a zone that no longer works
            if k in cur: continue
            x = s.x.get(mk_of(p)); why = ''
            if not k.startswith(today): pr.pop(k); continue
            hm = ky(now).hour * 60 + ky(now).minute
            if err and x is None: continue
            if p['sys'] == 'ger': why = 'вікно 10–13 закінчилось' if hm > 782 else 'ціна надто довго під рівнем' if (s.info.get('ger') or {}).get('over') else 'потік 4h змінився' if (s.info.get('ger') or {}).get('F4', 1) <= 0 else 'ціна відійшла від рівня' if x.price > p['lv'] + .35 * p['A'] else ''
            elif p['sys'] == 'ngt': why = 'ніч закінчилась' if hm > 302 else ''
            elif p['sys'] == 'ath': why = 'розвороту вгору не вийшло' if s.x.get('XAU') is not None else ''
            elif p['sys'] in ('wkg', 'wkc'):
                if x is None: continue
                mv, rg = S.week(x); why = 'сильний тиждень закінчився' if not (abs(mv) > S.WK['mv'] and rg > S.WK['rg']) else 'на сьогодні вікно закрилось' if hm >= 1315 else 'ціна відійшла від рівня' if abs(x.price - p['lv']) > .35 * p['A'] else ''
            elif p['sys'] == 'ncr': why = 'ніч закінчилась' if hm > 605 else 'ривок згас' if x is not None and abs(x.price - x.c[-12]) < .15 * p['A'] else ''
            elif p['sys'] == 'eur': why = 'вікно 02–10 закрилось' if hm > 602 else 'пробій пішов далі без повернення' if x is not None and p['u'] * (p['lv'] - x.price) > .35 * p['A'] else ''
            else: why = 'вікно для входу закрилось' if not S.in_day_window(hm) else 'ціна відійшла від рівня' if abs(x.price - p['lv']) > .35 * p['A'] else ''
            if why:
                pr.pop(k)
                if on['prep']: say(f"✖️ {HM(now)} Відбій: {title(p)}. {why[0].upper() + why[1:]}.", None, None, True)
        full = sum(o['sys'] in CORE for o in op) >= MAXOPEN; hold = lambda p: full if p['sys'] in CORE else any(o['sys'] == p['sys'] and (p['sys'] != 'ncr' or o['m'] == p['m']) for o in op)
        if on['prep']:
            for k, p in cur.items():
                if k in pr or 'P' + k in sent or hold(p): continue
                if p['sys'] in ('wkg', 'wkc'):                                 # the pullbacks follow one another: one warning an hour is enough
                    if (now - pd.Timestamp(st.get('last' + p['sys'], '2000-01-01'))).total_seconds() < 3600: continue
                    st['last' + p['sys']] = str(now)
                if p['sys'] == 'ath' and (now - pd.Timestamp(st.get('lasta', '2000-01-01'))).total_seconds() < 3600: continue      # near the record zones follow one another: one an hour is enough
                if p['sys'] == 'ath': st['lasta'] = str(now)
                sent.append('P' + k); pr[k] = {q: (float(p[q]) if p[q] is not None else None) if q in ('lv', 'A', 'E', 'd') else p[q] for q in ('sys', 'u', 'lv', 'A', 'E', 'd')}; pr[k]['m'] = mk_of(p)
                say(prep_text(p, s, st), None if p['E'] is None else s.pic(p, True), None, p['sys'] == 'ngt')
        m = st.setdefault('m', {}); m['ticks'] = (m.get('ticks', []) + [int(time.time())])[-1500:]; m['dur'] = (m.get('dur', []) + [round(time.time() - T0, 1)])[-120:]
        if err: m['err'] = (m.get('err', []) + [f'{ky(now):%d.%m %H:%M} {q}' for q in err])[-30:]
        return err

# ---------------------------------------------------------------- texts
def P(sys, x, m=None): return f'{x:.5f}' if m == 'EUR' or sys == 'eur' else f'{x:.0f}' if m == 'BTC' else f'{x:.1f}' if sys == 'ger' or m == 'ETH' else f'{x:.2f}'
def title(e): return NAME[e['sys']] + (' ' + e['m'] if e.get('m') in COINS else '') + ', ' + ('купівля' if e['u'] > 0 else 'продаж')
COMM = 5.                                       # commission of the account, $ per lot on gold and currencies (none on indices)
GERLOT = 25                                      # euro a point in 1 lot of GER40, measured in the owner's MT5 on 29.12.2026: 1 lot, 9.87 points = 263.38 $. Gold 100 oz, BTC and ETH 1 coin, EURUSD and GBPUSD 10 $ a pip: the same way
def gerlot(st): v = float(st.get('gerlot') or 0); return v if v > 0 and v != 1 else GERLOT             # 1 was the wrong guess of the older versions
def lots(st, sys, d, s=None, m=None, price=0.):
    """-> (volume, loss at the stop in $): rounded DOWN, so that the stop with the commission costs no more than /risk (100 $ at first).
    d = distance to the stop: $ for gold, points for GER40, pips for EURUSD and GBPUSD"""
    usd = float(st.get('usd', 100)) * HALF.get(sys, 1); step = .01
    if sys == 'ger':                                                         # euro a point in 1 lot: it differs between brokers (1 to 25), so only the owner's own number counts: /gerlot
        if s is not None and time.time() - st.get('eurt', 0) > 3600:
            try: a, p = s.f.tick('EURUSD'); st['eur'] = p if p > .5 else st.get('eur', 1.2); st['eurt'] = time.time()
            except Exception: pass
        one = d * gerlot(st) * float(st.get('eur', 1.2))
    elif m in COINS: one = (d + .0004 * price) * float(st.get('coinlot', {}).get(m, 1))          # 1 lot = 1 coin unless /coinlot says otherwise; commission 0.04% of the price
    elif sys == 'eur': one = d * 1e5 + COMM                                    # 1 lot = 100 000 euro: 10 $ a pip
    elif sys in ('EURUSD', 'GBPUSD'): one = d * 10 + COMM
    else: one = d * 100 + COMM
    v = int(usd / one / step + 1e-9) * step; return round(v, 2), v * one
def volume(st, e, s=None, about=''):
    m = mk_of(e); v, loss = lots(st, e['sys'], e['d'], s, m, e['E']); usd = float(st.get('usd', 100)) * HALF.get(e['sys'], 1); half = ', половинний ризик' if e['sys'] in HALF else ''
    if v <= 0: return f"📦 Лот: навіть найменший обсяг дасть більше {usd:.0f}$ збитку, пропусти"
    return f"📦 Лот: {about}{v:.2f} (на стопі −{loss:.0f}$){half}" 
def warn(e, x, s):
    w = ''
    if x.age > 7: w += f"\n⚠️ Котирування відстають на {x.age:.0f} хв, звір ціну в MT5"
    if e['sys'] == 'ger' and s.src['GER'] == 'Deriv': w += f"\n⚠️ Звір у MT5: ціна справді була нижче {e['lv']:.0f} (±10) і останній імбаланс 4h угору"
    return w
def prep_text(p, s, st):
    m = mk_of(p); x = s.x[m]; y = p['sys']; t = f"⏳ {HM(srv([s.now()])[0])} Готуйся: {title(p)}\nЦіна зараз {P(y, x.price, m)}. {p['what'][0].upper() + p['what'][1:]}\n"
    if p['E'] is not None: u, d = p['u'], p['d']; t += f"Орієнтовно вхід {P(y, p['E'], m)}, стоп {P(y, p['E'] - u * d, m)}, ціль {P(y, p['E'] + u * S.RR[y] * d, m)}, 1 до {S.RR[y]}\n{volume(st, p, s, '≈ ')}\n"
    return t + f"{p['how']}\nШанс угоди {'до ' if p['sys'] == 'ger' and s.src['GER'] == 'Deriv' else ''}{p['ch']}, {p['lead']}" + warn(p, x, s)
def limit(e): return (e['T'] + MINRR[e['sys']] * e['S']) / (1 + MINRR[e['sys']])          # beyond this price the entry is too late
def past(e, x): return e['u'] * (x.price - limit(e)) > 0
def entry_text(e, x, late, skip, st, s):
    y, u, m = e['sys'], e['u'], mk_of(e); lim = limit(e); pip = m == 'EUR'
    t = f"{'⏭ Пропусти' if skip else '🟢 Вхід' if u > 0 else '🔴 Вхід'}: {title(e)} за {P(y, e['E'], m)}\n" + (f'Причина: {skip}\n' if skip else '')
    t += f"Стоп {P(y, e['S'], m)} ({P(y, e['d'], m) if m in COINS else format(e['d'] * (1e4 if pip else 1), '.1f')} {'п' if y == 'ger' or pip else '$'}), ціль {P(y, e['T'], m)}, 1 до {S.RR[y]}\nСпред {S.SPREAD[m] * (1e4 if pip else 1):g}{' п' if pip else ''} враховано\n{e['why'][0].upper() + e['why'][1:]}\nЦіна зараз {P(y, x.price, m)}. " + ('Уже пізно, не брати' if past(e, x) else f"Брати, поки не {'вище' if u > 0 else 'нижче'} {P(y, lim, m)}")
    if late > 2: t += f'\nСигнал був {late:.0f} хв тому'
    return t + ('' if skip else '\n' + volume(st, e, s)) + warn(e, x, s)

def status(s, st):
    out = []; x = s.x.get('XAU')
    if x is not None:
        A = x.A[-1]; t = [f"🥇 Золото {x.price:.2f}, денний хід {A:.0f}$"]; K, F = s.info.get('day', ([], pd.DataFrame()))
        for u, nm in ((1, 'вище'), (-1, 'нижче')):
            q = F[(F.u == u) & (u * (F.L - x.price) > 0)] if len(F) else F
            if len(q): r = q.loc[(u * q.L).idxmin()]; t.append(f"Денний фрактал {nm}: {r.L:.2f} ({abs(r.L - x.price) / A:.1f} ходу, від {pd.Timestamp(r.t):%d.%m})")
        w = (x.dk == x.dk[-1]) & (x.mk > 120) & (x.mk <= 600)
        if w.sum() > 60: t.append(f"Азія 02–10: {x.l[w].min():.2f} – {x.h[w].max():.2f}")
        t.append(f"Спокійний місяць для пробою Азії: {'так' if x.vr[-1] < 1 else 'ні'}")
        if s.info.get('ath') is not None: t.append(f"До історичного максимуму {s.info['ath']:.1f} ходу: стратегія {'працює' if s.info['ath'] < .5 else 'спить'}")
        out.append('\n'.join(t))
    g, x = s.info.get('ger'), s.x.get('GER')
    if x is not None and g: out.append(f"🇩🇪 GER40 {x.price:.1f}, денний хід {g['A']:.0f} п\nПотік 4h: {'вгору, шукаємо купівлю' if g['F4'] > 0 else 'вниз, сьогодні без угод'}\nМінімум 09–10 ({pd.Timestamp(g['day']):%d.%m}): {g['L']:.1f}{', знято' if g['sw'] is not None else ''}")
    c = []
    for m in COINS:
        x = s.x.get(m)
        if x is not None: mv, rg = S.week(x); c.append(f"{m} {P('wkc', x.price, m)}: денний хід {x.A[-1]:.0f}$, за 5 діб {mv:+.1f} ходу (треба понад 2), розмах {rg:.1f} (треба понад 4), місяць {'тихий' if x.vr[-1] < S.NC['quiet'] else 'гучний'} ({x.vr[-1]:.2f}, треба до 0.9)")
    if c: out.append('🪙 Крипта\n' + '\n'.join(c))
    x = s.x.get('EUR')
    if x is not None: q, d, L, u = S.eur_state(x); out.append(f"💶 EURUSD {x.price:.5f}, денний хід {x.A[-1] * 1e4:.0f} п\nВчора {q:.2f} денного ходу (треба до {S.ER['quiet']:g}), {'максимум' if u > 0 else 'мінімум'} 5 днів {L:.5f} ({d:.1f} ходу)")
    op = st.get('open', []); out.append('Відкриті за моїм обліком: ' + ('; '.join(f"{title(o)} {P(o['sys'], o['E'], o['m'])}" for o in op) if op else 'немає'))
    return '\n\n'.join(out)

def span(q):
    """trading days -> words"""
    a, _, b = q
    if b <= 1: return 'завтра'
    w = lambda n, one, few, many: f'{n} ' + (one if n % 10 == 1 and n % 100 != 11 else few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many)
    if b < 10: return f'{a:.0f}–{w(int(b), "день", "дні", "днів")}' if a < b else w(int(b), 'день', 'дні', 'днів')
    if b < 42: a, b = max(1, round(a / 5)), round(b / 5); return f'{a}–{w(b, "тиждень", "тижні", "тижнів")}' if a < b else w(b, 'тиждень', 'тижні', 'тижнів')
    if a >= 252: return 'понад рік'
    lo = f'{max(1, round(a / 5))} тиж' if a < 21 else f'{round(a / 21)}'; return f'{lo} – {w(round(b / 21), "місяць", "місяці", "місяців")}'

def awake(s):
    """-> [(key, awake now, text)] of the systems that sleep for weeks"""
    out = []; x = s.x.get('XAU')
    if x is not None:
        mv, rg = S.week(x); out.append(('wkg', abs(mv) > S.WK['mv'] and rg > S.WK['rg'], f"{NAME['wkg']}. За 5 діб {mv:+.1f} денного ходу. Чекаю відкат і злам у бік руху, 02:00–22:00."))
        if s.info.get('ath') is not None: out.append(('ath', s.info['ath'] < .5, f"{NAME['ath']}. До рекорду менше половини денного ходу."))
    for m in COINS:
        x = s.x.get(m)
        if x is None: continue
        mv, rg = S.week(x); out += [('wkc:' + m, abs(mv) > S.WK['mv'] and rg > S.WK['rg'], f"{NAME['wkc']} {m}. За 5 діб {mv:+.1f} денного ходу. Чекаю відкат і злам у бік руху, 02:00–22:00."), ('ncr:' + m, bool(x.vr[-1] < S.NC['quiet']), f"{NAME['ncr']} {m}. Місяць став тихим, чекаю ривка 02:00–10:00.")]
    return out

def active(s, st):
    """the screen 'which systems work now, which sleep and for how long'"""
    on = sw(st); now = ky(srv([s.now()])[0]); hm = now.hour * 60 + now.minute; wd = now.weekday() < 5; A, Z, O = [], [], []; op = st.get('open', [])
    def put(k, live, txt, nm=None):
        nm = nm or NAME[k]
        if not on[k]: O.append(NAME[k]) if NAME[k] not in O else None; return
        (A if live else Z).append((f"🟢 {nm}\n{txt}\nПопередження: {S.WARN[k]}" if live else f"😴 {nm}\n{txt}"))
    sleep = lambda k, v: f"Прокидається зазвичай через {span(S.wake(k, v))}"
    g = s.info.get('ger')
    if g:
        fresh = pd.Timestamp(g['day']).date() == now.date()
        if g['F4'] > 0:
            w = 'Сьогодні вхід уже був, далі завтра з 10:00' if fresh and g['hit'] else 'На сьогодні вікно закрите, далі наступного дня з 10:00' if hm > 780 or not wd else f"Вікно йде до 13:00, рівень {g['L']:.1f}{', уже знято' if g['sw'] is not None else ''}" if hm >= 600 and fresh else 'Вікно 10:00–13:00, дві третини входів до 11:00'
            put('ger', True, f"Потік 4h вгору. {w}. Угода буває в кожен другий такий день")
        else: put('ger', False, 'Потік 4h вниз, купівель немає. ' + sleep('ger', 0))
    else: put('ger', False, 'Котирування з\'являться о 09:00, тоді скажу точно')
    x = s.x.get('XAU')
    if x is None: put('day', False, 'Котирувань зараз немає, глянь Пінг', 'Золото')
    if x is not None:
        a, p = x.A[-1], x.price; F = s.info.get('day', ([], pd.DataFrame()))[1]; q = []
        for u in (1, -1):
            f = F[(F.u == u) & (u * (F.L - p) > 0)] if len(F) else F
            if len(f): q.append((abs(f.L - p).min() / a, u * p + abs(f.L - p).min(), u))
        if q:
            d, L, u = min(q); ch, n = next((c, n) for lo, hi, c, n in S.DAYCH if lo <= d < hi); L = L * u
            put('day', True, f"Найближчий денний фрактал {'вище' if u > 0 else 'нижче'}: {L:.2f}, до нього {d:.1f} денного ходу. Шанс угоди сьогодні близько {ch}%" + (f", наступна зазвичай через {n} дн" if n else '') + '. Вікна 03–05, 10–14, 15–20')
        mv, rg = S.week(x)
        put('ngt', abs(mv) > 1, f"Тиждень рухливий ({mv:+.1f} денного ходу за 5 діб, треба понад 1). О 02:00 перевірю ще 5 умов. Вікно 02:00–05:00, угода буває кожної п'ятої такої ночі" if abs(mv) > 1 else f"Тиждень рівний: {abs(mv):.1f} денного ходу за 5 діб, треба понад 1. " + sleep('ngt', abs(mv)))
        ok = abs(mv) > S.WK['mv'] and rg > S.WK['rg']; put('wkg', ok, f"За 5 діб {mv:+.1f} денного ходу, розмах {rg:.1f}. Вхід буває в 9 з 10 таких днів, 02:00–22:00" if ok else f"За 5 діб {abs(mv):.1f} денного ходу з 2 потрібних, розмах {rg:.1f} з 4. " + sleep('wkg', min(abs(mv) / 2, rg / 4)))
        if s.info.get('ath') is not None: d = s.info['ath']; put('ath', d < .5, f"До рекорду {d:.1f} денного ходу. Входи будь-коли в робочі години" if d < .5 else f"До рекорду {d:.0f} денних ходів, треба менше 0,5. " + sleep('ath', d))
    for m in COINS:
        x = s.x.get(m)
        if x is None: put('wkc', False, 'Котирувань зараз немає, глянь Пінг', f"Крипта {m}"); continue
        mv, rg = S.week(x); ok = abs(mv) > S.WK['mv'] and rg > S.WK['rg']; v = x.vr[-1]
        put('wkc', ok, f"За 5 діб {mv:+.1f} денного ходу, розмах {rg:.1f}. Вхід буває в 8–9 з 10 таких днів, 02:00–22:00" if ok else f"За 5 діб {abs(mv):.1f} денного ходу з 2 потрібних, розмах {rg:.1f} з 4. " + sleep('wkc', min(abs(mv) / 2, rg / 4)), f"{NAME['wkc']} {m}")
        ok = bool(v < S.NC['quiet']); put('ncr', ok, f"Місяць тихий ({v:.2f}). Потрібен рух {S.NC['th'] * x.A[-1]:.0f}$ за годину між 02:00 і 10:00, більшість до 06:00. Угода буває кожної третьої тихої ночі" if ok else f"Місяць гучний: {v:.2f}, треба менше 0,9. " + sleep('ncr', v), f"{NAME['ncr']} {m}")
    x = s.x.get('EUR')
    if x is None: put('eur', False, 'Котирувань зараз немає, глянь Пінг')
    else:
        q, d, L, u = S.eur_state(x); ch = next(c for a, b, c in S.EURCH if a <= d < b); lv = f"{'максимуму' if u > 0 else 'мінімуму'} 5 днів {L:.5f}"
        if q >= S.ER['quiet']: put('eur', False, f"Вчора був гучний день: {q:.2f} денного ходу, треба до {S.ER['quiet']:g}. Найраніше завтра з 02:00, а наступна угода зазвичай через 1–4 тижні")
        elif hm >= 600 or not wd: put('eur', False, f"На сьогодні вікно 02:00–10:00 закрите. Найраніше наступного дня, якщо сьогодні день спокійний. Наступна угода зазвичай через 1–4 тижні")
        else: put('eur', True, f"Вчора був спокійний день ({q:.2f}). До {lv} ще {max(d, 0):.1f} денного ходу. Шанс угоди сьогодні {ch}. Вікно 02:00–10:00")
    t = [f"📡 Стратегії зараз, {now:%d.%m %H:%M}" + ('' if wd else '. Вихідний: входи з понеділка')]
    t += ['ПРАЦЮЮТЬ'] + A if A else ['Зараз жодна не активна']
    if Z: t += ['СПЛЯТЬ'] + Z
    if O: t.append('⬜️ Вимкнені тобою: ' + ', '.join(O))
    if op: t.append('Відкриті за обліком: ' + '; '.join(f"{title(o)} {P(o['sys'], o['E'], o['m'])}" for o in op))
    return '\n\n'.join(t + ['Строки взяті з історії: у половині випадків чекати доводилось саме стільки. Це не обіцянка.'])

def panel(st):
    on = sw(st); return dict(text='Натисни, щоб увімкнути або вимкнути:', markup=dict(inline_keyboard=[[dict(text=f"{'✅' if on[k] else '⬜️'} {NAME[k]} · {HOURS[k]}", callback_data='sw:' + k)] for k in DEFAULT]))
def toggle(st, k):
    if k in DEFAULT: st.setdefault('sw', {})[k] = not sw(st)[k]

def ping(s, st, asked=None, rtt=None):
    m = st.get('m', {}); T = [t for t in m.get('ticks', []) if t > time.time() - 3600]; g = np.diff(T); t = ['🏓 Пінг']; bad = []
    if asked is not None: t.append(f"Твоє повідомлення дійшло за {max(0, asked):.0f} с" + (f", Telegram відповідає за {rtt:.0f} мс" if rtt else ''))
    hm = pd.Timestamp.now(tz='Europe/Kiev'); rest = hm.weekday() > 4 or not (1, 30) <= (hm.hour, hm.minute) <= (22, 10)
    if rest: t.append('Зараз я не стежу за ринком (будні 02:00–22:10), але на зв\'язку')
    t.append(f"Опитування: щохвилини. За годину {len(T)} перевірок" + (f", найдовша пауза {g.max() / 60:.1f} хв" if len(g) else ''))
    if len(g) and g.max() > 240: bad.append('була довга пауза')
    if m.get('ticks'): a = time.time() - m['ticks'][-1]; t.append(f"Остання перевірка {a:.0f} с тому, тривала {m['dur'][-1]} с (в середньому {np.mean(m['dur']):.1f})")
    for key, nm in (('XAU', 'Золото'), ('GER', 'GER40'), ('BTC', 'BTC'), ('ETH', 'ETH'), ('EUR', 'EURUSD')):
        try:
            if s.src[key] == 'biquote': t.append(f"{nm}: джерело biquote з нічними свічками, {s.x[key].price:.1f}, остання свічка {'вчасна' if s.x[key].age < 2 else f'відстає на {s.x[key].age:.0f} хв'}, підгонка до MT5 {-(s.off or 0):+.0f} п")
            elif s.src[key] == 'Deriv': a, p = s.f.tick(key); t.append(f"{nm}: котирування {p:.{5 if key == 'EUR' else 2}f}, вік {a:.0f} с" if a < 600 else f"{nm}: ринок закритий" if a > 1e8 else f"{nm}: котирування стоять {a / 60:.0f} хв (закрито або збій)")
            elif s.x.get(key) is not None: t.append(f"{nm}: джерело {s.src[key]}, остання свічка {'вчасна' if s.x[key].age < 2 else f'відстає на {s.x[key].age:.0f} хв'}")
        except Exception as e: t.append(f"{nm}: джерело не відповідає ({repr(e)[:60]})"); bad.append(nm + ' без даних')
    for k, q in s.f.log.items(): t.append(f"{k}: відповідь {np.median(q['ms']):.0f} мс, збоїв {q['bad']} з {q['ok'] + q['bad']}" + (f" ({q['err']})" if q['bad'] else ''))
    day = f"{pd.Timestamp.now(tz='Europe/Kiev'):%d.%m}"; er = [e for e in m.get('err', []) if e.startswith(day)]; t.append(f"Помилок сьогодні: {len(er)}" + (f". Остання: {er[-1]}" if er else ''))
    t.append(f"Ця робота GitHub триває {(time.time() - s.boot) / 60:.0f} хв із 330, далі сама запустить наступну"); on = sw(st); t.append('Увімкнено: ' + (', '.join(NAME[k] for k in SYS + ('EURUSD', 'GBPUSD') if on[k]) or 'нічого') + (' (пауза)' if st.get('paused') else ''))
    t.append('Висновок: ' + ('увага, ' + ', '.join(bad) if bad else 'усе працює')); return '\n'.join(t)

def replay(s, days=35):
    """signals of the stored candles with their results (night needs minutes and is not here)"""
    on = {}; L = [f'Сигнали за {days} днів на цих котируваннях (без нічної):']; since = np.datetime64(srv([s.now() - pd.Timedelta(days=days)])[0].to_datetime64(), 'ns'); x = s.ctx('XAU', s.candles('XAU', 300), s.candles('XAU', 3600)); g = s.ger_view(); tot = 0
    for e in sorted(S.day(x, since)[0] + S.ath(x, since)[0] + S.ger(g, since)[0] + S.strong_week(x, since, 'XAU', 'wkg'), key=lambda q: q['t']):
        q = g if e['sys'] == 'ger' else x; i = int(np.searchsorted(q.t, e['t'])) + 1; u, d = e['u'], e['d']; lo = u * ((q.l if u > 0 else q.h)[i:] - e['E']) <= -d; hi = u * ((q.h if u > 0 else q.l)[i:] - e['E']) >= S.RR[e['sys']] * d
        a = np.argmax(lo) if lo.any() else 10**9; b = np.argmax(hi) if hi.any() else 10**9; r = None if a == b else -1 if a < b else S.RR[e['sys']]; tot += r or 0
        L.append(f"{ky(pd.Timestamp(e['t']) + pd.Timedelta(minutes=5)):%d.%m %H:%M} {title(e)} {P(e['sys'], e['E'])}, стоп {P(e['sys'], e['E'] - u * d)}: {'ще відкрита' if r is None else f'{r:+d}R'}")
    return '\n'.join(L + [f'Разом {tot:+d}R'])

def picture(e, x, prep=False, q=None):
    """above: 1m candles close up with the position (what does not fit is shown by an arrow at the edge); below: the whole position to scale on 5m. q = 1m candles; None = only the 5m part"""
    try:
        import chart as C, matplotlib.pyplot as plt; y, u, E, d, m_ = e['sys'], e['u'], e['E'], e['d'], mk_of(e); T, St = E + u * S.RR[y] * d, E - u * d; lv = e.get('lv'); a_ = '≈ ' if prep else ''
        def draw(ax, q, whole, step):
            C._style(ax); ax.tick_params(labelsize=12); m = len(q); w = max(24, int(m * .27)); end = m + w; price = float(q.c.iloc[-1]); lo, hi = min(q.l.min(), E), max(q.h.max(), E); R = max(hi - lo, .12 * d)
            v = [lo, hi, St, T] if whole else [lo, hi] + [z for z in (St, T, lv) if z is not None and lo - .8 * R <= z <= hi + .8 * R]; b, t = min(v), max(v); p = (t - b) * (.05 if whole else .09); b, t = b - p, t + p; ax.set_ylim(b, t); ax.set_xlim(-1, end)
            ax.yaxis.set_major_formatter(C.matplotlib.ticker.FormatStrFormatter('%.4f' if m_ == 'EUR' else '%.1f' if m_ in ('XAU', 'ETH') and t - b < 12 else '%.0f')); C._candles(ax, *[q[z].values for z in 'ohlc'])
            x0 = m + 1 if prep else min(m - 1, max(0, int(np.searchsorted(q.t.values, np.datetime64(pd.Timestamp(e['t'])), side='right')) - .5)); al = .16 if prep else .24
            ax.add_patch(C.Rectangle((x0, min(E, St)), end - x0, d, fc=C.STOPC, alpha=al, lw=0)); ax.add_patch(C.Rectangle((x0, min(E, T)), end - x0, abs(T - E), fc=C.TARGET, alpha=al * .85, lw=0)); lab = []
            for z, nm, c in ((E, 'вхід', C.TXT), (St, 'стоп', C.STOPC), (T, 'ціль', C.TARGET)):
                ax.hlines(z, x0, end, color=c, lw=1.8, ls='--' if prep else '-'); lab.append((min(max(z, b), t), f'{a_}{nm} {P(y, z, m_)}' + (' ↑' if z > t else ' ↓' if z < b else ''), c))
            ax.hlines(price, m - 1, end, color=C.TRIG, lw=1.1, ls=':'); lab.append((price, f'ціна {P(y, price, m_)}', C.TRIG))
            if lv is not None and b < lv < t:
                ax.hlines(lv, 0, end, color=C.LEVEL, lw=1.8, zorder=1)
                if not whole: up = (q.l.head(m // 5).min() + q.h.head(m // 5).max()) / 2 < lv; ax.text(1, lv, f'рівень {P(y, lv, m_)}', color=C.LEVEL, fontsize=12, va='bottom' if up else 'top', zorder=8)
            if whole: lab = lab[:3]
            n0 = len(ax.texts); C._labels(ax, lab, end - .5)
            for z in ax.texts[n0:]: z.set_fontsize(12)
            k = M.to_kyiv(q.t.values); tk = [i for i in range(m) if (k[i].hour * 60 + k[i].minute) % step == 0]; ax.set_xticks(tk); ax.set_xticklabels([f'{k[i]:%H:%M}' for i in tk])
        q5 = x.all.tail(110).reset_index(drop=True)
        if q is None: fig, ax = plt.subplots(figsize=(9, 7.5), dpi=130); draw(ax, q5, True, 120); fig.subplots_adjust(left=.02, right=.9, top=.93, bottom=.05); y0 = .966
        else: fig, (ax, a2) = plt.subplots(2, 1, figsize=(9, 12), dpi=120, gridspec_kw=dict(height_ratios=[1.75, 1], hspace=.13)); draw(ax, q, False, 30 if len(q) <= 200 else 60); draw(a2, q5, True, 120); a2.set_title('5m: уся позиція в масштабі', color=C.MUTED, fontsize=12, loc='left'); fig.subplots_adjust(left=.02, right=.9, top=.955, bottom=.03); y0 = .978
        fig.patch.set_facecolor(C.BG); fig.text(.02, y0, f"{title(e)}{' · готуйся' if prep else ''} · {'1m' if q is not None else '5m'}, час Київ", color=C.TXT, fontsize=16, fontweight='bold', va='center'); b = io.BytesIO(); fig.savefig(b, format='png', facecolor=C.BG); plt.close(fig); return b.getvalue()
    except Exception as er: print('picture failed:', repr(er)[:200]); return None
