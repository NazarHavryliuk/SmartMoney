"""Structure v8 — flat, Pine-shaped reference implementation (scalars only, same statement order as the Pine script).
Model (range-aware "box"):
  dir  : trend (+1 / -1 / 0 = not started)
  E    : trend extreme (HH in up, LL in down)                      -> one edge of the box
  C    : pullback point after E (drawn = deepest), c1 = its level  -> other edge of the box
  R    : origin of the leg that made E
  imp  : impulse of E = distance from the previous structural point of the opposite type
  m    : margin = min(progPct% * imp, devATR * ATR)
Rules
  swing candidate : pullback >= devATR * ATR(14); level = body, or wick if >= clusterN wicks within tolATR * ATR
  BOS             : close beyond E by m          -> next confirmed swing = new E
  CHoCH           : close beyond prot by m       -> trend flips; prot = nearest of (c1, R)
  poke beyond E without such a close             -> ignored, old E stays
  deeper pullback without such a close           -> C moves (old C erased)
  everything else                                -> inside the box = range, not drawn
"""
import sys, math, numpy as np, pandas as pd
from struct_v5 import atr14, load_mt5

NA = float('nan')
FAR = 4500            # TradingView refuses to draw from a bar further back than ~5000 bars
na = lambda x: x != x


def v8(d, devATR=2.5, progPct=20.0, tolATR=0.25, clusterN=2, revSeq=False, spikeBars=0, revRetr=0.0, stepMax=0, rangeMin=0, arr=None):
    if arr is None:
        o, h, l, c = [d[x].values.astype(float) for x in ['o', 'h', 'l', 'c']]
    else:
        o, h, l, c = arr
    t = d['t'].values; n = len(o); A = atr14(h, l, c)
    mFrac = progPct / 100.0

    # ---- drawing arrays (Pine: ptP / ptB / ptK + labels + lines)
    ptR = []; life = []          # life: one record per drawn point: p, b, k, born (bar when drawn), dead (bar when erased or None)
    ptP = []; ptB = []; ptK = []; ptC = []     # ptC = colour: trend at the moment of drawing (+1 up / -1 down / 0 not started)

    def f_add(p, b, k):
        sz = len(ptP); ok = True
        if sz > 0:
            if ptK[sz - 1] == k:
                pl = ptP[sz - 1]
                if (k == 1 and p >= pl) or (k == -1 and p <= pl):
                    ptP.pop(); ptB.pop(); ptK.pop(); ptC.pop(); ptR.pop()['dead'] = i
                else:
                    ok = False
        if ok:
            ptP.append(p); ptB.append(b); ptK.append(k); ptC.append(dir_)
            ptR.append(dict(p=p, b=b, k=k, born=i, dead=None)); life.append(ptR[-1])

    def f_popIfBar(b):
        sz = len(ptP)
        if sz > 0:
            if ptB[sz - 1] == b:
                ptP.pop(); ptB.pop(); ptK.pop(); ptC.pop(); ptR.pop()['dead'] = i

    def f_recolor(fromB, kOld, newDir):
        # the new trend's colour starts at the turning point = the extreme point of the old trend at or after bar fromB
        sz = len(ptP); best = -1
        if sz > 0:
            for j in range(sz - 1, -1, -1):
                if ptB[j] < fromB:
                    break
                if ptK[j] == kOld:
                    if best < 0:
                        best = j
                    elif (kOld == -1 and ptP[j] < ptP[best]) or (kOld == 1 and ptP[j] > ptP[best]):
                        best = j
        if best >= 0:
            for j in range(best, sz):
                ptC[j] = newDir

    def f_lastOpp(k):          # price of the last drawn point of type -k, or na
        r = NA
        sz = len(ptP)
        if sz > 0:
            for j in range(sz - 1, -1, -1):
                if ptK[j] == -k:
                    r = ptP[j]; break
        return r

    # ---- state (Pine: var)
    state = 1; ext = h[0]; extBar = 0
    dir_ = 0
    eP = NA; eB = -1
    cP = NA; cB = -1; c1 = NA
    rP = NA; rB = -1
    imp = 0.0; awaitingE = False
    iHp = NA; iHb = -1; iLp = NA; iLb = -1
    oppAfterB = -1
    oppAfterE = NA                  # last swing of type -dir confirmed after E   (origin for the next BOS)
    orgP = NA; orgB = -1            # extreme swing of type dir after C            (origin for the next CHoCH)
    x1P = NA; x1B = -1              # extreme opposite swing after the origin      (first reaction of the reversal)
    y1P = NA; y1B = -1              # extreme trend-side swing after x1            (higher low / lower high before the break)
    impRef = NA                     # keeps the impulse of the first extreme after a flip measured from the origin
    runH = NA; runHb = -1; runL = NA; runLb = -1   # raw extremes since the last BOS / CHoCH bar
    ranges = []; rgOpen = False     # shaded ranges: dict(left, right, top, bottom)
    dirA = np.zeros(n, int); eA = np.full(n, np.nan); cA = np.full(n, np.nan); rgA = np.zeros(n, bool)
    i = 0
    events = []; erased = []; added = []; evD = []     # evD = break lines to draw: (kind, dir, level, fromBar, atBar)
    nBox = 0                        # swings confirmed since the trend extreme E was set (= how long the box has lived)

    for i in range(1, n):
        atr = A[i]
        if na(atr):
            continue
        dev = devATR * atr; tol = tolATR * atr

        def f_level(isHigh, bar):
            cnt = 0
            for j in range(bar - 2, bar + 3):
                if 0 <= j <= i:
                    if isHigh and h[j] >= h[bar] - tol: cnt += 1
                    if (not isHigh) and l[j] <= l[bar] + tol: cnt += 1
            if isHigh:
                return h[bar] if cnt >= clusterN else max(o[bar], c[bar])
            return l[bar] if cnt >= clusterN else min(o[bar], c[bar])

        # running raw extremes (used only if the trend flips before the new extreme is confirmed)
        if na(runH) or h[i] > runH: runH = h[i]; runHb = i
        if na(runL) or l[i] < runL: runL = l[i]; runLb = i

        # ---------- 1. zigzag swing candidate (at most one per bar)
        swK = 0; swP = NA; swB = -1
        if state == 1:
            if h[i] > ext:
                ext = h[i]; extBar = i
            elif ext - l[i] >= dev:
                swK = 1; swP = f_level(True, extBar); swB = extBar
                state = -1; ext = l[i]; extBar = i
        else:
            if l[i] < ext:
                ext = l[i]; extBar = i
            elif h[i] - ext >= dev:
                swK = -1; swP = f_level(False, extBar); swB = extBar
                state = 1; ext = h[i]; extBar = i

        # ---------- 2. swing handler
        if swK != 0:
            nBox += 1
            if dir_ == 0:
                if swK == 1:
                    if na(iHp) or swP > iHp:
                        iHp = swP; iHb = swB; f_add(swP, swB, 1)
                else:
                    if na(iLp) or swP < iLp:
                        iLp = swP; iLb = swB; f_add(swP, swB, -1)
            elif swK == dir_:
                if awaitingE:
                    ref = f_lastOpp(swK)
                    if na(ref): ref = rP
                    if not na(impRef): ref = impRef
                    impRef = NA
                    if not na(ref): imp = abs(swP - ref)
                    eP = swP; eB = swB
                    f_add(swP, swB, swK)
                    awaitingE = False
                    nBox = 0
                    cP = NA; cB = -1; c1 = NA
                    oppAfterE = NA; oppAfterB = -1; orgP = NA; orgB = -1
                    x1P = NA; x1B = -1; y1P = NA; y1B = -1
                else:
                    if not na(cP):
                        if swB > cB:
                            if na(orgP) or (dir_ == 1 and swP > orgP) or (dir_ == -1 and swP < orgP):
                                orgP = swP; orgB = swB
                                x1P = NA; x1B = -1; y1P = NA; y1B = -1
                            elif not na(x1P):
                                if swB > x1B:
                                    if na(y1P) or (dir_ == 1 and swP > y1P) or (dir_ == -1 and swP < y1P):
                                        y1P = swP; y1B = swB
            else:
                if not na(eP):
                    if swB > eB: oppAfterE = swP; oppAfterB = swB
                if not awaitingE:
                    if na(cP):
                        cP = swP; cB = swB; c1 = swP
                        f_add(swP, swB, swK)
                        orgP = NA; orgB = -1
                        x1P = NA; x1B = -1; y1P = NA; y1B = -1
                    elif (swK == -1 and swP < cP) or (swK == 1 and swP > cP):
                        f_popIfBar(cB)
                        cP = swP; cB = swB; c1 = swP
                        f_add(swP, swB, swK)
                        orgP = NA; orgB = -1
                        x1P = NA; x1B = -1; y1P = NA; y1B = -1
                    elif not na(orgP):
                        if swB > orgB:
                            if na(x1P) or (dir_ == 1 and swP < x1P) or (dir_ == -1 and swP > x1P):
                                x1P = swP; x1B = swB
                                y1P = NA; y1B = -1

        # ---------- 2b. range: the box [E, C] has lived rangeMin swings without a break
        if rangeMin > 0 and dir_ != 0 and (not awaitingE) and (not na(eP)) and (not na(cP)) and nBox >= rangeMin:
            top = max(eP, cP); bot = min(eP, cP)
            if not rgOpen:
                ranges.append(dict(left=max(eB, i - FAR), right=i, top=top, bottom=bot)); rgOpen = True
            else:
                ranges[-1]['right'] = i; ranges[-1]['top'] = top; ranges[-1]['bottom'] = bot

        # ---------- 3. breaks
        m = min(mFrac * imp, dev)
        doFlip = 0; doBos = False
        if dir_ == 0:
            if (not na(iHp)) and (not na(iLp)):
                hh = iHp - iLp
                mi = min(mFrac * hh, dev)          # same cap as everywhere: without it a huge first box can stay unbroken for thousands of bars
                if c[i] > iHp + mi:
                    imp = hh; doFlip = 1
                elif c[i] < iLp - mi:
                    imp = hh; doFlip = -1
        else:
            prot = NA; protB = -1
            if not na(c1):
                prot = c1; protB = cB
                if not na(rP):
                    if (dir_ == 1 and rP > c1) or (dir_ == -1 and rP < c1):
                        prot = rP; protB = rB
            elif not na(rP):
                prot = rP; protB = rB
            if (not na(prot)) and dir_ * (prot - c[i]) > m:
                doFlip = -dir_
            elif (not na(eP)) and (not awaitingE) and dir_ * (c[i] - eP) > m:
                doBos = True

        if doBos:
            impRef = NA
            rgOpen = False
            events.append((i, 'BOS_up' if dir_ == 1 else 'BOS_down', eP))
            isSpike = False
            if spikeBars > 0:
                if not na(cP):
                    if cB - eB <= spikeBars:
                        isSpike = True
                        # the pullback after E lasted spikeBars candle(s) and the trend went on: a spike inside the impulse, erase both points
                        erased.append((eB, cB, i))
                        f_popIfBar(cB)
                        f_popIfBar(eB)
                        impRef = cP
            if stepMax > 0:
                if (not na(cP)) and (not na(orgP)) and (not na(x1P)):
                    if x1B > orgB and nBox <= stepMax and dir_ * (orgP - eP) > 0:
                        # the box held only pullback + one step (a new low/high that did not hold) + its reaction, then the trend went on: draw the step
                        f_add(orgP, orgB, dir_)
                        f_add(x1P, x1B, -dir_)
                        impRef = cP
                        added.append(('step', orgB, x1B, i))
            if not isSpike: evD.append(('BOS', dir_, eP, max(eB, i - FAR), i))
            if not na(oppAfterE): rP = oppAfterE; rB = oppAfterB
            elif not na(cP): rP = cP; rB = cB
            awaitingE = True
            eP = NA; eB = -1; cP = NA; cB = -1; c1 = NA
            oppAfterE = NA; oppAfterB = -1; orgP = NA; orgB = -1
            x1P = NA; x1B = -1; y1P = NA; y1B = -1
            runH = h[i]; runHb = i; runL = l[i]; runLb = i

        if doFlip != 0:
            impRef = NA
            rgOpen = False
            if dir_ == 0:
                events.append((i, 'start_up' if doFlip == 1 else 'start_down', 0.0))
                rP = iHp if doFlip == -1 else iLp
                rB = iHb if doFlip == -1 else iLb
                f_recolor(iLb if doFlip == 1 else iHb, -doFlip, doFlip)
            else:
                events.append((i, 'CHoCH_up' if doFlip == 1 else 'CHoCH_down', 0.0))
                evD.append(('CHoCH', doFlip, prot, max(protB, i - FAR), i))
                if na(eP):                       # flipped before the new extreme got confirmed
                    xb = runHb if dir_ == 1 else runLb
                    eP = f_level(dir_ == 1, xb); eB = xb
                    f_add(eP, eB, dir_)
                hasOrigin = False
                sz = len(ptP)
                if sz > 0:
                    if ptK[sz - 1] != dir_:
                        if (not na(cP)) and (not na(orgP)):
                            f_add(orgP, orgB, dir_)
                            rP = orgP; rB = orgB; hasOrigin = True
                            if revSeq or revRetr > 0:
                                if (not na(x1P)) and (not na(y1P)):
                                    okr = True
                                    if revRetr > 0:
                                        okr = abs(x1P - y1P) <= revRetr / 100.0 * abs(x1P - orgP)
                                    if okr:
                                        # reversal sequence: first reaction and the higher low / lower high before the break
                                        f_add(x1P, x1B, -dir_)
                                        f_add(y1P, y1B, dir_)
                                        impRef = orgP
                                        added.append(('rev', x1B, y1B, i))
                if not hasOrigin: rP = eP; rB = eB
                f_recolor(eB, dir_, doFlip)
            dir_ = doFlip
            awaitingE = True
            eP = NA; eB = -1; cP = NA; cB = -1; c1 = NA
            oppAfterE = NA; oppAfterB = -1; orgP = NA; orgB = -1
            x1P = NA; x1B = -1; y1P = NA; y1B = -1
            runH = h[i]; runHb = i; runL = l[i]; runLb = i

        dirA[i] = dir_; eA[i] = eP; cA[i] = cP; rgA[i] = rgOpen

    pts = [dict(p=ptP[j], b=ptB[j], k=ptK[j], c=ptC[j]) for j in range(len(ptP))]
    v8.erased = erased; v8.added = added; v8.evD = evD; v8.ranges = ranges
    v8.life = life; v8.trace = dict(dir=dirA, E=eA, C=cA, rng=rgA)
    return pts, events, t


def fmt(x): return pd.Timestamp(x).strftime('%d.%m %H:%M')

if __name__ == '__main__':
    d = load_mt5(sys.argv[1]); d = d[(d.t >= sys.argv[2]) & (d.t <= sys.argv[3])].reset_index(drop=True)
    show = sys.argv[4] if len(sys.argv) > 4 else sys.argv[2]
    prog = float(sys.argv[5]) if len(sys.argv) > 5 else 20.0
    pts, ev, t = v8(d, progPct=prog)
    print('POINTS'); [print(fmt(t[p['b']]), round(p['p'], 5), 'H' if p['k'] == 1 else 'L') for p in pts if pd.Timestamp(t[p['b']]) >= pd.Timestamp(show)]
    print('EVENTS'); [print(fmt(t[e[0]]), e[1]) for e in ev if pd.Timestamp(t[e[0]]) >= pd.Timestamp(show)]
