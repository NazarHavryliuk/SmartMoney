#!/usr/bin/env python3
"""Live monitor: EURUSD and GBPUSD (edition 9, below) plus gold and GER40 (gold_ger.py, rules in strat.py).

Every 5 minutes inside the trading hours it takes the 5m candles from Twelve Data, runs the same engine the backtest was made with
(mtf_engine.setups_leg + simulate) on the last 120 days and sends to Telegram:
  - a morning brief: trends of 1h and 4h, the allowed direction, the 1h levels whose sweep is awaited, red news of the day;
  - 'a level is swept': an idea is open, with the 5m level whose break gives the entry and the time until which the idea lives;
  - 'entry': side, price, stop, target, RR, and the price beyond which the entry is no longer worth taking;
  - how the trade of the engine ended (stop / target / 22:00), and a reminder to close before 22:00 Kyiv.
Every message comes with a chart (chart.py): 1h with the structure, the range and the liquidity levels, 5m with the sweep, the entry level and the trade.
The chat has buttons and commands: the state of both pairs, a chart of one pair, pause / resume, sweep messages on / off. Only the owner's chat is answered.

  python monitor.py --loop 330     work for 330 minutes, a check every minute (the GitHub workflow does this and starts the next job itself)
  python monitor.py --test         one check, plus a test message with the state of both pairs
  python monitor.py --backtest 300 download 300 days and print the trades the rules give on this price feed

Environment: TWELVE_KEY (Twelve Data API key), TG_TOKEN and TG_CHAT (Telegram bot token and chat id).
Candles and the list of messages already sent are kept in ./store (the workflow keeps this folder in the Actions cache, not in git)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault('SM_BASE', HERE)
import numpy as np, pandas as pd
import mtf_engine as M
import gold_ger as G
import caller as K

PAIRS = {'EURUSD': 'EUR/USD', 'GBPUSD': 'GBP/USD'}
TRIG = dict(trigger='frac', micro_ttl=18, prom_atr=1.5, f5n=3); CFG5 = dict(M.CFG, devATR=1.5)
RULES = dict(min_rr=M.MIN_RR, news=True, h4=True, eod=M.EOD)
NEED_DAYS = 120      # history the engine gets: from 90 days on, a run on the cut history gave the same trades as the run on all of it (lab/warmup_test.py)
FRESH = 25           # minutes: an event older than this is not announced (a late start must not pour out old signals)
STORE = os.environ.get('SM_STORE', os.path.join(HERE, 'store'))
CLS = {'A': ('лоу корекції', 'хай корекції'), 'B': ('зубець корони', 'зубець корони'), 'C': ('рівень імпульсу', 'рівень імпульсу')}
SPREAD_POINTS = 1    # the API gives no spread; the FundingPips median on both pairs is 1 point

# ---------------------------------------------------------------- time
def utc_to_server(ts):
    """UTC (naive) -> the clock the engine works in: New York + 7 h, as in the MT5 history the rules were tested on"""
    return (pd.DatetimeIndex(pd.to_datetime(ts)).tz_localize('UTC').tz_convert('America/New_York').tz_localize(None) + pd.Timedelta(hours=7))

def kyiv(ts_server):
    return M.to_kyiv([ts_server])[0]

def now_utc():
    return pd.Timestamp.now(tz='UTC').tz_localize(None)

def in_session(u):
    """True for candles inside the forex week as MT5 shows it: Monday 00:00 - Friday 24:00 in the engine's clock (Sunday 17:00 - Friday 17:00 New York).
    Twelve Data also returns quotes of Saturday and Sunday; the history the rules were tested on has none, and they distort the 1h structure and the levels"""
    return np.asarray(utc_to_server(u).dayofweek < 5)

# ---------------------------------------------------------------- candles
def td_fetch(symbol, key, end=None, n=5000):
    """5m candles from Twelve Data, oldest first: DataFrame(u = open time UTC, o, h, l, c). end: only candles before this UTC moment"""
    import requests
    p = dict(symbol=symbol, interval='5min', outputsize=n, timezone='UTC', order='ASC', apikey=key)
    if end is not None: p['end_date'] = pd.Timestamp(end).strftime('%Y-%m-%d %H:%M:%S')
    r = requests.get('https://api.twelvedata.com/time_series', params=p, timeout=40); j = r.json()
    if j.get('status') == 'error' or 'values' not in j: raise RuntimeError(f"Twelve Data {symbol}: {j.get('code')} {str(j.get('message'))[:200]}")
    df = pd.DataFrame(j['values']); df['u'] = pd.to_datetime(df['datetime'])
    for a, b in (('open', 'o'), ('high', 'h'), ('low', 'l'), ('close', 'c')): df[b] = df[a].astype(float)
    df = df[['u', 'o', 'h', 'l', 'c']].sort_values('u').drop_duplicates('u')
    return df[in_session(df.u.values)].reset_index(drop=True)

def load_store(pair):
    f = os.path.join(STORE, pair + '.csv')
    if not os.path.exists(f): return pd.DataFrame(columns=['u', 'o', 'h', 'l', 'c'])
    df = pd.read_csv(f); df['u'] = pd.to_datetime(df['u']); return df

def save_store(pair, df):
    os.makedirs(STORE, exist_ok=True); df.to_csv(os.path.join(STORE, pair + '.csv'), index=False)

def gaps(df, start):
    """True when the candles do not cover [start, now] without a hole longer than a weekend plus a holiday (4 days)"""
    if len(df) == 0 or df.u.iloc[0] > start + pd.Timedelta(days=4): return True
    return bool((df.u[df.u >= start].diff() > pd.Timedelta(days=4)).any())

def update(pair, key, now, days=NEED_DAYS, pause=8.0, log=print):
    """stored candles + the newest ones; when the history is short or has a hole, it is downloaded again page by page (8 requests a minute are allowed)"""
    old = load_store(pair); new = td_fetch(PAIRS[pair], key); start = now - pd.Timedelta(days=days)
    df = pd.concat([old[~old.u.isin(new.u)], new]).sort_values('u').reset_index(drop=True)
    df = df[in_session(df.u.values)].reset_index(drop=True)                    # candles of a weekend kept by an earlier version are dropped
    if gaps(df, start):
        log(f'{pair}: history is short or has a hole, downloading {days} days'); df = new
        while len(df) and df.u.iloc[0] > start:
            time.sleep(pause); more = td_fetch(PAIRS[pair], key, end=df.u.iloc[0])
            more = more[more.u < df.u.iloc[0]]
            if len(more) == 0: break
            df = pd.concat([more, df]).reset_index(drop=True)
    df = df[df.u >= now - pd.Timedelta(days=days + 10)].reset_index(drop=True)
    save_store(pair, df); return df

def to_engine(df, now):
    """closed candles only, in the engine's clock and columns"""
    d = df[df.u + pd.Timedelta(minutes=5) <= now].reset_index(drop=True)
    return pd.DataFrame(dict(t=utc_to_server(d.u.values), o=d.o.values, h=d.h.values, l=d.l.values, c=d.c.values, spread=SPREAD_POINTS))

# ---------------------------------------------------------------- engine
def analyze(pair, m5):
    S, D = M.setups_leg(pair, m5cfg=CFG5, m5=m5, **TRIG)
    return D, M.simulate(S, D, 'mkt', 'struct', **RULES)

P5 = lambda x: f'{x:.5f}'
PIP = lambda x: f'{abs(x) / 1e-4:.1f} п'
HM = lambda ts: kyiv(ts).strftime('%H:%M')
ARROW = {1: '↑', -1: '↓', 0: '?'}

def in_window_soon(ts_server, minutes=90):
    """does an entry window (Kyiv) contain any 5m close from ts to ts + minutes"""
    return any(M.session(kyiv(ts_server + pd.Timedelta(minutes=m))) is not None for m in range(0, minutes + 1, 5))

def news_today(pair, day_kyiv):
    try: nw = pd.read_csv(M.NEWS_FILE)
    except FileNotFoundError: return [], None
    nw = nw[nw.cur.isin(M.NEWS_CUR[pair])]; k = pd.to_datetime(nw.utc, utc=True).dt.tz_convert('Europe/Kiev')
    last = k.max().date() if len(k) else None
    return [f"{t.strftime('%H:%M')} {c} {str(x).split('+')[0]}" for t, c, x in zip(k, nw.cur, nw.title) if t.date() == day_kyiv], last

def brief(pair, D):
    L = D['live']; d = L['d1']; lines = [f"{pair} {P5(L['price'])}"]
    if d == 0: lines.append('1h: тренд не визначений → без угод')
    elif L['h4'] != d: lines.append(f"1h {ARROW[d]} · 4h {ARROW[L['h4']]} → без угод: тренди не збігаються")
    else:
        side = 'LONG' if d > 0 else 'SHORT'; tg = L['target']
        lines.append(f"1h {ARROW[d]} · 4h {ARROW[L['h4']]} → шукаємо {side}" + (f", ціль {P5(tg)} ({PIP(tg - L['price'])})" if tg is not None else '') + (' · 1h у боковику' if L['rng'] else ''))
        if L['levels']:
            lines.append('Рівні, зняття яких чекаємо (' + ('нижче' if d > 0 else 'вище') + ' ціни):')
            for q in L['levels'][:5]:
                lines.append(f"  {P5(q['level'])} · {CLS[q['cls']][0 if d > 0 else 1]}{', структурний' if q['struct'] else ''} · {PIP(q['dist'])} · глибина {q['depth']:.1f}")
        else: lines.append('Незнятих рівнів у діапазоні немає: чекаємо, поки сформуються')
        if L['idea']: lines.append(idea_line(pair, L))
    return '\n'.join(lines)

def idea_line(pair, L):
    i = L['idea']; d = L['d1']
    if i['rf'] is None: return f"Ідея відкрита до {HM(i['until'])}: глибокого фрактала 5m для входу ще немає"
    return f"Чекаю закриття 5m {'вище' if d > 0 else 'нижче'} {P5(i['rf'])} до {HM(i['until'])} → {'LONG' if d > 0 else 'SHORT'}"

def events(pair, D, tr, sent, st={}):
    """-> [(id, text)] of what happened on the last candles and has not been announced yet"""
    T = D['T']; L = D['live']; now = L['t']; fresh = now - pd.Timedelta(minutes=FRESH); out = []
    # a level is swept: an idea is open (with the 1h and the 4h trend, no red news, and an entry window within its 90 minutes)
    for s in D['sweeps']:
        ts = pd.Timestamp(T[s['k']]) + pd.Timedelta(minutes=5); tdir = -s['side']; eid = f"{pair}:S:{ts:%Y%m%d%H%M}"
        alive = bool(L['idea'] and L['d1'] == tdir and ts >= L['idea']['t0'])            # its idea is still open: announce it even if the monitor has only just started
        if not (ts > fresh or alive) or eid in sent or s['h4'] != tdir or s['news'] or not in_window_soon(ts): continue
        txt = f"🎯 {pair} · знято {CLS[s['cls']][0 if tdir > 0 else 1]} {P5(s['level'])} о {HM(ts)} (глибина {s['depth']:.1f})\n"
        if L['idea'] and L['d1'] == tdir: txt += idea_line(pair, L) + (f"\nЦіль {P5(L['target'])}, стоп буде за {P5(L['idea']['ext'])}" if L['target'] is not None else '')
        else: txt += 'Ідею вже закрито' if ts < now else ''
        out.append((eid, txt.strip()))
    for x in tr:
        d = x['dir']; eid = f"{pair}:E:{x['te']:%Y%m%d%H%M}"
        if x['te'] > fresh and eid not in sent:
            lim = (x['tp'] + 2 * x['sl']) / 3                                     # beyond this price the target is closer than 2 stops
            out.append((eid, f"{'🟢' if d > 0 else '🔴'} {pair} ВХІД {'LONG' if d > 0 else 'SHORT'} {P5(x['pe'])} о {HM(x['te'])}\nСтоп {P5(x['sl'])} ({x['risk_pips']:.1f} п) · Ціль {P5(x['tp'])} · RR {x['rr']:.1f}\n"
                             f"Брати, поки ціна не {'вище' if d > 0 else 'нижче'} {P5(lim)} (далі RR менше 2)\n{G.volume(st, dict(sys=pair, d=x['risk_pips']))}\nЗакрити до 22:00"))
        xid = f"{pair}:X:{x['te']:%Y%m%d%H%M}"
        if eid in sent and xid not in sent and x['how'] in ('stop', 'target', 'eod') and x['tx'] > fresh:
            out.append((xid, f"{'🛑' if x['how'] == 'stop' else '🏁' if x['how'] == 'target' else '⏰'} {pair}: угода від {HM(x['te'])} закрита за правилами: {'стоп' if x['how'] == 'stop' else 'ціль' if x['how'] == 'target' else 'час 22:00'}, результат {x['r']:+.2f}R"))
        rid = f"{pair}:R:{x['te']:%Y%m%d%H%M}"; kn = kyiv(now)
        if eid in sent and rid not in sent and x['how'] == 'time' and kn.hour == 21 and kn.minute >= 40 and kyiv(x['te']).date() == kn.date():
            out.append((rid, f"⏰ {pair}: угода від {HM(x['te'])} ще відкрита. О 22:00 закрити"))
    return out

def brief_text(pair, D):
    kn = kyiv(D['live']['t']); nt, last = news_today(pair, kn.date())
    txt = f"📊 Зведення {kn:%d.%m %H:%M} (Київ)\n" + brief(pair, D) + ('\nЧервоні новини сьогодні: ' + '; '.join(nt) if nt else '\nЧервоних новин сьогодні немає')
    if last is not None and (pd.Timestamp(last) - pd.Timestamp(kn.date())).days < 7: txt += f'\n! Календар новин для {pair} закінчується {last:%d.%m}: онови data/news_high.csv'
    return txt

# ---------------------------------------------------------------- telegram, state
KEYS = [['📊 Графік 1m', '📡 Активні стратегії', '⚙️ Вимикачі'], ['🥇 Рівні зараз', '📈 EURUSD', '📈 GBPUSD'], ['📞 Дзвінок', '🏓 Пінг', '❓ Довідка'], ['🔕 Пауза', '🔔 Увімкнути', '🎯 Зняття вкл/викл']]
COMMANDS = [('chart', 'Графік 1m з позицією: відкриті угоди і «Готуйся»'), ('active', 'Які стратегії працюють, які сплять і скільки чекати'), ('strategies', 'Увімкнути або вимкнути стратегії'), ('call', 'Дзвінок на сигнал про вхід: коли і на які стратегії'), ('ping', 'Чи все працює і чи не відстає'), ('gold', 'Рівні золота, GER40, BTC і ETH'), ('risk', 'Скільки $ втрачати на стопі: /risk 100'), ('gerlot', 'Євро за пункт в 1 лоті GER40: /gerlot 25'), ('coinlot', 'Монет в 1 лоті BTC і ETH: /coinlot 1 1'), ('spread', 'Спред золота, GER40, BTC, ETH: /spread 0.65 2.5 20 1 0.3'), ('status', 'Стан обох пар з графіками'), ('eurusd', 'Графік і стан EURUSD'), ('gbpusd', 'Графік і стан GBPUSD'), ('pause', 'Вимкнути повідомлення'),
            ('resume', 'Увімкнути повідомлення'), ('sweeps', 'Повідомлення «знято рівень»: увімкнути або вимкнути'), ('help', 'Що вміє бот')]
HELP = ('Я тільки попереджаю, угод сам не відкриваю. Стежу в будні з 02:00 до 22:10 за Києвом.\n\n'
        '⏳ Готуйся: ціна біля місця, де може бути вхід. Рівні ще приблизні.\n🟢🔴 Вхід: точна ціна, стоп, ціль і межа, далі якої вже пізно.\n✖️ Відбій: зона більше не працює.\n🏁🛑 Чим закінчилось.\n\n'
        'Кожен «Вхід» я вважаю взятим. Не взяв: натисни «Не брав цю угоду» під ним. Чотири короткі стратегії (золото і GER40) ділять 2 місця; сильний тиждень, нічна крипта і євро мають власні місця.\n\n'
        '📡 Активні стратегії: що працює, що спить, скільки чекати і за скільки прийде попередження\n⚙️ Вимикачі: увімкнути або вимкнути стратегію\n📊 Графік 1m: свіжий графік з позицією для відкритих угод і «Готуйся»\n📞 Дзвінок: один дзвінок у Telegram на сигнал «Вхід», коли дзвонити і на які стратегії\n🏓 Пінг: затримка, вік котирувань, паузи, помилки\n🥇 Рівні зараз: золото, GER40, BTC, ETH\n📈 EURUSD / GBPUSD: графік пари\n🎯 Зняття вкл/викл: лише для EURUSD і GBPUSD\n/risk 100: скільки $ втрачати на стопі, з цього я рахую лоти\n/gerlot 1: скільки євро за пункт в 1 лоті GER40\n/coinlot 1 1: скільки монет в 1 лоті BTC і ETH\n/spread 0.65 2.5 20 1: спред золота, GER40, BTC, ETH\n\n'
        'Після 22:10 і на вихідних нових сигналів немає, але відкриту крипту я веду далі і на кнопки відповідаю завжди.')

def tg_call(method, data=None, files=None, timeout=40):
    tok = os.environ.get('TG_TOKEN')
    if not tok: return None
    import requests
    try:
        r = requests.post(f'https://api.telegram.org/bot{tok}/{method}', data=data, files=files, timeout=timeout); j = r.json()
        if not j.get('ok'): print('telegram', method, 'error:', str(j)[:200])
        return j
    except Exception as e:
        print('telegram', method, 'failed:', repr(e)[:200]); return None

# ---------------------------------------------------------------- a phone call: caller.py, from the owner's second account
CALL_MODES = dict(off='Вимкнено', night='Лише вночі 22:00–09:00', all='Завжди')
CALL_OFF = ('EURUSD', 'GBPUSD')                                                # no calls on the old pairs unless switched on
def call_on(st, k): return bool(st.get('callsw', {}).get(k, k not in CALL_OFF))
def call_panel(st):
    m = st.get('call', 'all'); u = st.get('tguser'); d = K.load(STORE) if K.ready() else None
    t = '📞 Один дзвінок у Telegram, коли приходить «Вхід». Дзвонить твій другий акаунт. Скинь або зачекай, другого дзвінка не буде.\n\n'
    if not K.ready(): t += 'Ще бракує секретів GitHub: TG_API_ID і TG_API_HASH (my.telegram.org), і трьох рядків у monitor.yml.'
    elif not u: t += 'У головного акаунта немає username. Зроби його (Налаштування → Ім\'я користувача) і натисни «📞 Дзвінок» ще раз.'
    elif not d: t += 'Лишилось підключити другий акаунт. Відкрий цей чат на комп\'ютері, натисни «Підключити» і відскануй код телефоном з ДРУГОГО акаунта: Налаштування → Пристрої → Підключити пристрій.'
    else: t += f"Підключено: {d['name']} дзвонить на @{u}."
    row = lambda k, v, cur: [dict(text=('🔘 ' if cur else '⚪️ ') + v, callback_data='cl:' + k)]
    kb = [row(k, v, m == k) for k, v in CALL_MODES.items()] + [[dict(text=f"{'🔔' if call_on(st, k) else '🔕'} {G.NAME[k]}", callback_data='cs:' + k)] for k in G.SYS + CALL_OFF]
    if K.ready(): kb += [[dict(text='📞 Тест: подзвони зараз', callback_data='cl:test')], [dict(text='❌ Відключити другий акаунт', callback_data='cl:unlink')]] if d else [[dict(text='🔑 Підключити другий акаунт', callback_data='cl:link')]]
    return t, dict(inline_keyboard=kb)
def in_thread(f):
    import threading
    th = threading.Thread(target=f); th.start(); return th
def call_now(user, test=False):
    """one call, in a thread: the checks go on while the phone rings"""
    def go():
        k, why = K.call(STORE, user); print('call:', k, why if k == 'ok' else '')
        if k == 'nologin': tg_send('📞 Не подзвонив: другий акаунт не підключений' + (f' ({why})' if why else '') + '. Натисни «📞 Дзвінок» → «Підключити».')
        elif k == 'bad': tg_send('📞 Дзвінок не пройшов: ' + why)
        elif test: tg_send('📞 Подзвонив. ' + dict(missed='Ти не відповів.', rejected='Ти скинув, усе працює.', answered='Ти підняв, усе працює.')[why])
    return in_thread(go)
def link_now(st):
    chat = os.environ.get('TG_CHAT'); last = [None]
    def show(png):
        old = last[0]; last[0] = None
        if png:
            j = tg_call('sendPhoto', data=dict(chat_id=chat, caption='🔑 Відскануй з ДРУГОГО акаунта: Налаштування → Пристрої → Підключити пристрій. Код змінюється кожні 30 секунд. Нікому його не пересилай.', protect_content=True), files=dict(photo=('qr.png', png, 'image/png')), timeout=60); last[0] = ((j or {}).get('result') or {}).get('message_id')
        if old: tg_call('deleteMessage', data=dict(chat_id=chat, message_id=old))
    def go():
        if K.link(STORE, chat, show, tg_send): p = call_panel(st); tg_send('🔑 Другий акаунт підключено.\n\n' + p[0], None, p[1])
    return in_thread(go)
def ring(st, key, text, now=None):
    """called once for every new 'Вхід' that may be taken"""
    m = st.get('call', 'all'); h = pd.Timestamp(now or now_utc()).tz_localize('UTC').tz_convert('Europe/Kiev').hour
    if m == 'off' or m == 'night' and 9 <= h < 22 or not call_on(st, key) or st.get('paused') or not K.ready() or not st.get('tguser') or not K.load(STORE): return None
    return call_now(st['tguser'])

def tg_send(text, png=None, markup=None, quiet=False):
    """a message to the owner's chat, with the chart when there is one; the buttons stay under the input field"""
    chat = os.environ.get('TG_CHAT')
    if not os.environ.get('TG_TOKEN') or not chat: print('[no telegram' + (', with a chart' if png else '') + ']\n' + text + '\n'); return
    kb = json.dumps(markup or dict(keyboard=KEYS, resize_keyboard=True, is_persistent=True)); mute = dict(disable_notification=True) if quiet else {}
    if png is not None:
        j = tg_call('sendPhoto', data=dict(chat_id=chat, caption=text[:1024], reply_markup=kb, **mute), files=dict(photo=('chart.png', png, 'image/png')), timeout=60)
        if j and j.get('ok'):
            if len(text) > 1024: tg_call('sendMessage', data=dict(chat_id=chat, text=text[1024:], disable_web_page_preview=True))
            return
    tg_call('sendMessage', data=dict(chat_id=chat, text=text, disable_web_page_preview=True, reply_markup=kb, **mute))

def send_with_chart(text, pair=None, D=None, tr=None, m5=None):
    png = None
    if pair is not None and m5 is not None:
        try:
            import chart as CH
            png = CH.render(pair, m5, D, tr)
        except Exception as e: print('chart failed:', repr(e)[:300])
    tg_send(text, png)

def load_state():
    f = os.path.join(STORE, 'state.json')
    return json.load(open(f)) if os.path.exists(f) else dict(sent=[], brief='', err='')

def save_state(st):
    os.makedirs(STORE, exist_ok=True); st['sent'] = st['sent'][-600:]; json.dump(st, open(os.path.join(STORE, 'state.json'), 'w'), default=float)

def check(frames, st, send, want_brief=None):
    """frames: {pair: engine candles}. Sends what is new (send(text, pair, D, tr, m5)), updates st. Returns the engine results per pair.
    st['paused']: nothing is sent, events are still marked as announced; st['sweeps'] = False: 'a level is swept' is not sent"""
    res = {}; quiet = bool(st.get('paused'))
    for pair, m5 in frames.items():
        D, tr = analyze(pair, m5); res[pair] = (D, tr); L = D['live']
        if L is None: continue
        for eid, txt in events(pair, D, tr, set(st['sent']), st):
            if not quiet and not (':S:' in eid and st.get('sweeps', True) is False): send(txt, pair, D, tr, m5)
            st['sent'].append(eid)
            if ':E:' in eid and not quiet: ring(st, pair, f'Сигнал на вхід. {pair}')
    live = [(p, res[p]) for p in res if res[p][0]['live'] is not None]
    if live:
        kn = kyiv(live[0][1][0]['live']['t']); day = kn.strftime('%Y-%m-%d')
        due = want_brief if want_brief is not None else (kn.weekday() < 5 and (kn.hour, kn.minute) >= (9, 40) and kn.hour < 13 and st.get('brief') != day)
        if due:
            if not quiet or want_brief:
                for pair, (D, tr) in live: send(brief_text(pair, D), pair, D, tr, frames[pair])
            if want_brief is None: st['brief'] = day
    return res

SPR = lambda: f"золото {G.S.SPREAD['XAU']:g}$, GER40 {G.S.SPREAD['GER']:g} п, BTC {G.S.SPREAD['BTC']:g}$, ETH {G.S.SPREAD['ETH']:g}$, EURUSD {G.S.SPREAD['EUR'] * 1e4:g} п"
def command(text, st, cache, send=send_with_chart, asked=None):
    """one message from the owner: a button or a /command. cache = dict(frames, res) of the last check"""
    t = text.strip().lower(); res = (cache or {}).get('res') or {}; frames = (cache or {}).get('frames') or {}
    def state_of(pairs):
        if not res: send('Даних ще немає: перша перевірка ринку буде за кілька хвилин.'); return
        for p in pairs:
            if p not in res or res[p][0]['live'] is None: send(f'{p}: даних ще немає, спробуй за кілька хвилин.'); continue
            D, tr = res[p]; send(brief_text(p, D), p, D, tr, frames[p])
    gg = (cache or {}).get('gg')
    if 'пінг' in t or t.startswith('/ping'):
        a = time.time(); ok = tg_call('getMe'); send(G.ping(gg, st, asked, (time.time() - a) * 1000 if ok else None) if gg else 'Ще запускаюсь, спробуй за хвилину.')
    elif 'дзвін' in t or t.startswith('/call'): p = call_panel(st); tg_send(p[0], None, p[1])
    elif 'графік' in t or t.startswith('/chart'):
        q = gg.now_pics(st) if gg and gg.x else []
        for a, b in q: tg_send(a, b)
        if not q: send('Зараз немає ні відкритої угоди, ні «Готуйся». Щойно з\'явиться, графік 1m прийде сам.')
    elif 'активні' in t or t.startswith('/active'): send(G.active(gg, st) if gg and gg.x else 'Даних ще немає: перша перевірка ринку буде за хвилину.')
    elif 'вимикачі' in t or 'стратегії' in t or t.startswith('/strategies'): p = G.panel(st); tg_send(p['text'], None, p['markup'])
    elif 'рівні' in t or 'золото' in t or t.startswith('/gold'): send(G.status(gg, st) if gg and gg.x else 'Даних ще немає: перша перевірка ринку буде за хвилину.')
    elif t.startswith('/gerlot'):                                            # /gerlot 25, or a real trade: lots, points, dollars
        eur = float(st.get('eur', 1.07))
        try:
            q = [float(z.replace(',', '.').strip('$')) for z in t.split()[1:]]; assert len(q) in (1, 3) and all(v > 0 for v in q); v = q[0] if len(q) == 1 else q[2] / (q[0] * q[1] * eur); n = next((k for k in (.1, 1, 5, 10, 20, 25, 50, 100) if abs(v / k - 1) < .08), None) if len(q) == 3 else None; v = n or round(v, 2); assert .05 <= v <= 200
            st['gerlot'] = v; send(f'Записав: 1 лот GER40 = {v:g}€ за пункт. Перевірка: стоп 30 пунктів на 0.10 лота = {.1 * 30 * v * eur:.0f}$.' + ('' if n or len(q) == 1 else ' Число не кругле, тож звір «Розмір контракту» в MT5.'))
        except Exception: send(f"Зараз 1 лот GER40 = {G.gerlot(st):g}€ за пункт." + '\n\nСпосіб 1. MT5 → GER40 → Специфікація → Розмір контракту. Якщо там 25, напиши: /gerlot 25\nСпосіб 2. За своєю угодою: лот, відстань від входу до виходу в пунктах, результат у $. Приклад: /gerlot 0.13 28.8 100')
    elif t.startswith('/risk'):
        try: q = float(t.split()[1].replace(',', '.').strip('$')); assert 0 < q <= 5000; st['usd'] = q; send(f'Записав: стоп не більше {q:g}$ на угоду.')
        except Exception: send(f"Зараз стоп не більше {st.get('usd', 100):g}$. Щоб змінити, напиши так: /risk 100")
    elif t.startswith('/spread'):
        try:
            q = [float(z.replace(',', '.')) for z in t.split()[1:6]]; assert len(q) in (2, 4, 5) and all(0 <= v < m for v, m in zip(q, (5, 30, 500, 50, 10))); q[4:] = [v / 1e4 for v in q[4:]]; st['spread'] = {**st.get('spread', {}), **dict(zip(('XAU', 'GER', 'BTC', 'ETH', 'EUR'), q))}; G.S.SPREAD.update(st['spread']); send('Записав спред: ' + SPR())
        except Exception: send('Зараз ' + SPR() + '. Щоб змінити, напиши так: /spread 0.65 2.5 20 1')
    elif t.startswith('/coinlot'):
        try: q = [float(z.replace(',', '.')) for z in t.split()[1:3]]; assert len(q) == 2 and all(0 < v <= 1000 for v in q); st['coinlot'] = dict(BTC=q[0], ETH=q[1]); send(f'Записав: 1 лот BTC = {q[0]:g} монет, 1 лот ETH = {q[1]:g} монет.')
        except Exception: q = st.get('coinlot', dict(BTC=1, ETH=1)); send(f"Зараз 1 лот BTC = {q['BTC']:g}, 1 лот ETH = {q['ETH']:g} монет. Щоб змінити, напиши так: /coinlot 1 1")
    elif 'eurusd' in t: state_of(['EURUSD'])
    elif 'gbpusd' in t: state_of(['GBPUSD'])
    elif 'стан' in t or t.startswith('/status') or t.startswith('/start'): state_of(list(res))
    elif 'пауза' in t or t.startswith('/pause'): st['paused'] = True; send('🔕 Мовчу. Стежити не перестаю; «Увімкнути» поверне повідомлення.')
    elif 'увімкнути' in t or t.startswith('/resume'): st['paused'] = False; send('🔔 Повідомлення увімкнено.')
    elif 'зняття' in t or t.startswith('/sweeps'):
        st['sweeps'] = not st.get('sweeps', True); send('🎯 Повідомлення «знято рівень»: ' + ('увімкнено.' if st['sweeps'] else 'вимкнено. Вхід приходитиме як і раніше.'))
    else: send(HELP)

def poll_commands(st, cache, wait=0):
    """answers what the owner wrote since the last look; waits up to `wait` seconds for a new message (long polling)"""
    chat = os.environ.get('TG_CHAT')
    if not os.environ.get('TG_TOKEN') or not chat: time.sleep(wait); return 0
    j = tg_call('getUpdates', data=dict(offset=st.get('upd', 0), timeout=int(max(0, wait)), allowed_updates=json.dumps(['message', 'callback_query'])), timeout=int(wait) + 20)
    if not j or not j.get('ok'): time.sleep(min(5, max(0, wait))); return 0
    n = 0
    for u in j['result']:
        st['upd'] = u['update_id'] + 1; m = u.get('message') or {}; cb = u.get('callback_query')
        if cb:                                                               # a button under a message: a switch or 'Не брав цю угоду'
            q = cb.get('message') or {}; note = ''
            if str((q.get('chat') or {}).get('id')) == str(chat):
                st['tguser'] = (cb.get('from') or {}).get('username') or st.get('tguser')
                k, _, v = str(cb.get('data')).partition(':'); at = dict(chat_id=chat, message_id=q.get('message_id'))
                if k == 'sw' and v in G.DEFAULT: G.toggle(st, v); note = G.NAME[v] + (': увімкнено' if G.sw(st)[v] else ': вимкнено'); tg_call('editMessageReplyMarkup', data=dict(at, reply_markup=json.dumps(G.panel(st)['markup'])))
                elif k in ('cl', 'cs'):
                    if v == 'test': note = 'Дзвоню'; call_now(st.get('tguser') or '', True)
                    elif v == 'link': note = 'Готую код, кілька секунд'; link_now(st)
                    elif v == 'unlink': note = 'Відключаю'; in_thread(lambda: (K.unlink(STORE), tg_send('🔑 Другий акаунт відключено.')))
                    elif k == 'cl' and v in CALL_MODES: st['call'] = v; note = CALL_MODES[v]
                    elif k == 'cs' and v in G.NAME: st.setdefault('callsw', {})[v] = not call_on(st, v); note = G.NAME[v] + (': дзвоню' if call_on(st, v) else ': без дзвінка')
                    if v not in ('test', 'link', 'unlink'): tg_call('editMessageReplyMarkup', data=dict(at, reply_markup=json.dumps(call_panel(st)[1])))
                elif k == 'no': had = len(st.get('open', [])); st['open'] = [o for o in st.get('open', []) if o['id'] != v]; note = 'Прибрав з обліку' if len(st['open']) < had else 'Її вже немає в обліку'; tg_call('editMessageReplyMarkup', data=dict(at, reply_markup=json.dumps(dict(inline_keyboard=[]))))
                n += 1
            tg_call('answerCallbackQuery', data=dict(callback_query_id=cb.get('id'), text=note)); continue
        if str((m.get('chat') or {}).get('id')) != str(chat) or not m.get('text'): continue          # only the owner's chat is answered
        st['tguser'] = (m.get('from') or {}).get('username') or st.get('tguser')
        try: command(m['text'], st, cache, asked=time.time() - m.get('date', time.time())); n += 1
        except Exception as e: print('command failed:', repr(e)[:300])
    if j['result']: save_state(st)
    return n

# ---------------------------------------------------------------- run modes
def trading_hours(now):
    k = pd.Timestamp(now).tz_localize('UTC').tz_convert('Europe/Kiev'); return k.weekday() < 5 and (9, 30) <= (k.hour, k.minute) <= (22, 10)      # EURUSD, GBPUSD

def work_hours(now):
    k = pd.Timestamp(now).tz_localize('UTC').tz_convert('Europe/Kiev'); return k.weekday() < 5 and (1, 30) <= (k.hour, k.minute) <= (22, 10)      # the market checks

def hello(gg, st):
    """after an upload or a restart by hand: says that the bot works and what it sees"""
    err = []
    try:
        if not gg.x: err = gg.scan(st)[2]
        if gg.x.get('GER') is None and G.sw(st)['ger']:
            x = gg.ger_view(); gg.info['ger'] = G.S.ger(x, x.t[-1] - np.timedelta64(20, 'h'))[1]
    except Exception as e: err.append(repr(e)[:200])
    tg_send('✅ Бот запущено, працюю постійно.'); tg_send(G.active(gg, st)); tg_send(G.ping(gg, st))
    if st.get('call', 'all') != 'off' and not (K.ready() and K.load(STORE)): tg_send('📞 Дзвінок на вхід ще не підключений. Натисни «📞 Дзвінок»: там написано, чого бракує.')
    if err: tg_send('Є проблеми:\n' + '\n'.join(err))

def one_pass(key, st, now, want_brief=None):
    frames = {}
    for pair in [p for p in PAIRS if G.sw(st)[p]]:
        df = update(pair, key, now); frames[pair] = to_engine(df, now)
        age = (now - (df.u.iloc[-1] + pd.Timedelta(minutes=5))).total_seconds() / 60 if len(df) else 1e9
        if age > 20 and st.get('stale') != f'{now:%Y%m%d}':                   # once a day: on a holiday the market is simply closed
            tg_send(f'{pair}: останні свічки запізнюються на {age:.0f} хв (свято або збій джерела), сигнали можуть бути неповні'); st['stale'] = f'{now:%Y%m%d}'
    res = check(frames, st, send_with_chart, want_brief); save_state(st); return dict(frames=frames, res=res)

def main():
    import signal
    def stop(*_): raise KeyboardInterrupt                                    # GitHub stops the job: save the candles first
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    ap = argparse.ArgumentParser(); ap.add_argument('--loop', type=float, default=0); ap.add_argument('--test', action='store_true'); ap.add_argument('--backtest', type=int, default=0)
    a = ap.parse_args(); key = os.environ.get('TWELVE_KEY')
    if not key: sys.exit('TWELVE_KEY is not set')
    if a.backtest:
        lines = [f'Перевірка на котируваннях Twelve Data, {a.backtest} днів']
        for pair in PAIRS:
            df = update(pair, key, now_utc(), days=a.backtest); D, tr = analyze(pair, to_engine(df, now_utc())); s = M.stats(tr)
            lines.append(f"{pair}: свічок {len(df)}, з {df.u.iloc[0]:%d.%m.%Y}; угод {s['n']}" + (f", плюсових {int(round(s['wr'] * s['n']))}, сума {s['tot']:+.1f}R" if s['n'] else ''))
            for x in tr: lines.append(f"  {pair};{x['te']:%Y-%m-%d %H:%M};{x['dir']};{x['pe']:.5f};{x['sl']:.5f};{x['tp']:.5f};{x['rr']};{x['r']};{x['how']}")
        print('\n'.join(lines)); tg_send('\n'.join(lines)[:3900]); return
    st = load_state(); gg = G.GG(STORE); gg.ring = ring; cache = dict(gg=gg)
    tg_call('setMyCommands', data=dict(commands=json.dumps([dict(command=c, description=d) for c, d in COMMANDS])))
    if a.test:
        err = gg.check(st, tg_send); gg.save()
        try: tg_send(G.status(gg, st)); tg_send(G.replay(gg)[:3900])
        except Exception as e: err.append(repr(e)[:200])
        if err: tg_send('Проблеми з новими стратегіями:\n' + '\n'.join(err))
        cache.update(one_pass(key, st, now_utc(), want_brief=True)); tg_send(G.ping(gg, st)); tg_send('Монітор працює: дані отримано, двигун порахував. Далі повідомлення приходитимуть самі. Кнопки внизу чату; «Довідка» пояснює, що є що.')
        poll_commands(st, cache); return
    t_end = time.time() + a.loop * 60; fx = -1
    row = [0]; fxe = 0
    def report(e, now):                                                      # a lost connection for a moment is not news: told after 5 bad checks in a row, once an hour
        print('error:', e)
        if row[0] < 5: return
        if st.get('err') != f'{now:%Y%m%d%H}': tg_send('Монітор: помилка ' + str(e)[:300]); st['err'] = f'{now:%Y%m%d%H}'
    try:
        if os.environ.get('HELLO') == 'true': hello(gg, st)
        elif not work_hours(now_utc()):                                      # at night: load the levels for the buttons, no messages
            for e in gg.scan(st)[2]: print('error:', e)
        while True:
            now = now_utc()
            if work_hours(now):
                try:                                                         # gold and GER40: every minute
                    er = gg.check(st, tg_send); row[0] = row[0] + 1 if er else 0
                    for e in er: report(e, now)
                except Exception as e: row[0] += 1; report(repr(e), now)
            elif int(time.time()) // 60 % 5 == 0:                               # nights and weekends: the open trades on BTC and ETH
                try:
                    for e in gg.follow(st, tg_send): print('error:', e)
                except Exception as e: print('error:', repr(e)[:200])
            save_state(st)
            if trading_hours(now) and any(G.sw(st)[p] for p in PAIRS) and int(time.time() - 15) // 300 != fx:       # EURUSD, GBPUSD: after every 5m candle
                fx = int(time.time() - 15) // 300
                try: cache.update(one_pass(key, st, now_utc()))
                except Exception as e: fxe += 1; row[0] = 5 if fxe >= 3 else row[0]; report(repr(e), now)
                else: fxe = 0
                save_state(st)
            nxt = (int(time.time()) // 60 + 1) * 60 + 8                      # 8 seconds after the minute closes
            if nxt > t_end: break
            while time.time() < nxt - 1: poll_commands(st, cache, wait=min(25, nxt - time.time()))        # between two checks the bot answers the buttons
    finally: gg.save(); save_state(st)

if __name__ == '__main__': main()
