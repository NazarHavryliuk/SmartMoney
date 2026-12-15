"""Structure v4 — exact port of Structure v4 pine. Only structural points. Returns events + per-bar state."""
import numpy as np, pandas as pd

def rma(x, n):
    out = np.full(len(x), np.nan); s = np.nan
    for i, v in enumerate(x):
        if np.isnan(v): continue
        s = v if np.isnan(s) else (s*(n-1)+v)/n
        out[i] = s
    return out

def atr14(h, l, c):
    tr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1)))); tr[0] = h[0]-l[0]
    return rma(tr, 14)

def structure_v5(d, devATR=2.5, maxAge=100, byWick=False, tolATR=0.25, clusterN=2, brkATR=0.0, brkFrac=0.0, strict=False, debug=False):
    o, h, l, c = [d[x].values.astype(float) for x in ['o', 'h', 'l', 'c']]
    t = d['t'].values; n = len(d); a = atr14(h, l, c)
    def level(isH, i):
        tol = tolATR * a[i]; cnt = 0
        for j in range(i-2, i+3):
            if 0 <= j < n:
                if isH and h[j] >= h[i] - tol: cnt += 1
                if (not isH) and l[j] <= l[i] + tol: cnt += 1
        return (h[i] if cnt >= clusterN else max(o[i], c[i])) if isH else (l[i] if cnt >= clusterN else min(o[i], c[i]))
    dir_ = 0; state = 1; ext = h[0]; extBar = 0
    sH = sHb = sL = sLb = strong = strongBar = None; sLdrawn = sHdrawn = False
    zH = zHb = zL = zLb = None; drawnBars = set(); lastKind = None; zzHs = []; zzLs = []; lastHp = lastLp = None
    events = []; points = []
    dirs = np.zeros(n, int); strongs = np.full(n, np.nan); sHs = np.full(n, np.nan); sLs = np.full(n, np.nan)
    for i in range(1, n):
        if np.isnan(a[i]): continue
        dev = devATR * a[i]; m = brkATR * a[i]
        if brkFrac > 0 and lastHp is not None and lastLp is not None: m = max(m, brkFrac * abs(lastHp - lastLp))
        dq = []
        if state == 1:
            if h[i] > ext: ext, extBar = h[i], i
            elif ext - l[i] >= dev:
                lvl = level(True, extBar); zH, zHb = lvl, extBar
                zzHs.append((lvl, extBar))
                if dir_ == 1:
                    baseH = lastHp if (strict and lastHp is not None) else sH
                    if baseH is None or lvl > baseH + m:
                        if sL is not None and not sLdrawn: strong, strongBar = sL, sLb; dq.append((sL, sLb, 'HL'))
                        sH, sHb = lvl, extBar; sL = None; sLdrawn = False; sHdrawn = True; dq.append((sH, sHb, 'HH'))
                else:
                    if sH is None or lvl > sH or dir_ == 0: sH, sHb = lvl, extBar
                state = -1; ext, extBar = l[i], i
        else:
            if l[i] < ext: ext, extBar = l[i], i
            elif h[i] - ext >= dev:
                lvl = level(False, extBar); zL, zLb = lvl, extBar
                zzLs.append((lvl, extBar))
                if dir_ == -1:
                    baseL = lastLp if (strict and lastLp is not None) else sL
                    if baseL is None or lvl < baseL - m:
                        if sH is not None and not sHdrawn: strong, strongBar = sH, sHb; dq.append((sH, sHb, 'LH'))
                        sL, sLb = lvl, extBar; sH = None; sHdrawn = False; sLdrawn = True; dq.append((sL, sLb, 'LL'))
                else:
                    if sL is None or lvl < sL or dir_ == 0: sL, sLb = lvl, extBar
                state = 1; ext, extBar = h[i], i
        bu = h[i] if byWick else c[i]; bd = l[i] if byWick else c[i]
        alive = strong is not None and (strict or (i - strongBar) <= maxAge)
        if dir_ == 1:
            if sH is not None and bu > sH + m:
                events.append((t[i], 'BOS_up', sH, t[sHb]))
                if sL is not None:
                    strong, strongBar = sL, sLb
                    if not sLdrawn: dq.append((sL, sLb, 'origin L'))
                sH = sL = None; sLdrawn = False
            ref, refb = (strong, strongBar) if alive else (sL, sLb)
            if ref is not None and bd < ref - m:
                events.append((t[i], 'CHoCH_down', ref, t[refb]))
                if (not alive) and sL is not None and not sLdrawn: dq.append((sL, sLb, 'L'))
                if zH is not None:
                    strong, strongBar = zH, zHb
                    if zHb not in drawnBars: dq.append((zH, zHb, 'origin H'))
                dir_ = -1; sH = sL = None; sHdrawn = sLdrawn = False
        elif dir_ == -1:
            if sL is not None and bd < sL - m:
                events.append((t[i], 'BOS_down', sL, t[sLb]))
                if sH is not None:
                    strong, strongBar = sH, sHb
                    if not sHdrawn: dq.append((sH, sHb, 'origin H'))
                sL = sH = None; sHdrawn = False
            ref, refb = (strong, strongBar) if alive else (sH, sHb)
            if ref is not None and bu > ref + m:
                events.append((t[i], 'CHoCH_up', ref, t[refb]))
                if (not alive) and sH is not None and not sHdrawn: dq.append((sH, sHb, 'H'))
                if zL is not None:
                    strong, strongBar = zL, zLb
                    if zLb not in drawnBars: dq.append((zL, zLb, 'origin L'))
                dir_ = 1; sH = sL = None; sHdrawn = sLdrawn = False
        else:
            if sH is not None and bu > sH + m:
                dir_ = 1
                if sL is not None: strong, strongBar = sL, sLb; dq.append((sL, sLb, 'L'))
                dq.append((sH, sHb, 'H')); sH = None
            elif sL is not None and bd < sL:
                dir_ = -1
                if sH is not None: strong, strongBar = sH, sHb; dq.append((sH, sHb, 'H'))
                dq.append((sL, sLb, 'L')); sL = None
        for p, b, kind in sorted(dq, key=lambda x: x[1]):
            if b in drawnBars: continue
            isLow = kind in ('LL','HL','L','origin L')
            # keep alternation: insert the opposite extreme between two same-type points
            if lastKind is not None and isLow == lastKind:
                cands = [(v, bb) for v, bb in (zzHs if isLow else zzLs) if bb < b and bb not in drawnBars]
                if cands:
                    v, bb = max(cands) if isLow else min(cands)
                    drawnBars.add(bb); points.append((t[bb], v, 'alt H' if isLow else 'alt L', t[i]))
                    if isLow: lastHp = v
                    else: lastLp = v
            drawnBars.add(b); points.append((t[b], p, kind, t[i])); lastKind = isLow
            if isLow: lastLp = p
            else: lastHp = p
            zzHs = [x for x in zzHs if x[1] > b]; zzLs = [x for x in zzLs if x[1] > b]
        dirs[i] = dir_; strongs[i] = strong if strong is not None else np.nan
        sHs[i] = sH if sH is not None else np.nan; sLs[i] = sL if sL is not None else np.nan
    return events, points, pd.DataFrame(dict(t=t, dir=dirs, strong=strongs, sH=sHs, sL=sLs))

def load_mt5(path):
    df = pd.read_csv(path, sep='\t'); df['t'] = pd.to_datetime(df['<DATE>'] + ' ' + df['<TIME>'])
    return df.rename(columns={'<OPEN>':'o','<HIGH>':'h','<LOW>':'l','<CLOSE>':'c'})[['t','o','h','l','c']].reset_index(drop=True)

if __name__ == '__main__':
    import sys
    d = load_mt5(sys.argv[1]); d = d[(d.t >= sys.argv[2]) & (d.t <= sys.argv[3])].reset_index(drop=True)
    ev, pts, st = structure_v5(d, maxAge=int(sys.argv[4]) if len(sys.argv)>4 else 100, brkATR=float(sys.argv[5]) if len(sys.argv)>5 else 0.0, brkFrac=float(sys.argv[6]) if len(sys.argv)>6 else 0.0, strict=(len(sys.argv)>7 and sys.argv[7]=='strict'))
    f = lambda x: pd.Timestamp(x).strftime('%d.%m %H:%M')
    print('EVENTS'); [print(f(e[0]), f"{e[1]:11s}", round(e[2],5), '@', f(e[3])) for e in ev]
    print('POINTS (point time, level, kind, drawn at)'); [print(f(p[0]), round(p[1],5), f"{p[2]:9s}", 'drawn', f(p[3])) for p in pts]
