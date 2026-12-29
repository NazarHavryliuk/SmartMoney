"""A real Telegram call from the owner's SECOND account (bots cannot call). The account is linked once with a QR code sent to the owner's chat.
GitHub secrets: TG_API_ID and TG_API_HASH (my.telegram.org), TG2_PASS only when the second account has a cloud password.
The login is kept in store/caller.bin, encrypted with a key made of the secrets: the file alone is useless. The account does one thing here: it calls the owner.
It is connected only for the time of a call. Nobody speaks: a call that is picked up is ended at once."""
import os, io, json, time, base64, hashlib, asyncio, secrets, threading
RING = 45                                        # seconds the phone rings
QRS = 6                                          # a code lives about 30 seconds: how many are shown one after another
LOCK = threading.Lock()                          # one connection at a time: two at once would make Telegram cancel the login

def ready(): return bool(os.environ.get('TG_API_ID', '').strip().isdigit() and os.environ.get('TG_API_HASH', '').strip())
def _path(store): return os.path.join(store, 'caller.bin')
def _box():
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(('caller|' + os.environ.get('TG_TOKEN', '') + '|' + os.environ['TG_API_HASH'].strip()).encode()).digest()))
def load(store):
    try: return json.loads(_box().decrypt(open(_path(store), 'rb').read()))
    except Exception: return None                # not linked, or the secrets were changed
def _save(store, d):
    os.makedirs(store, exist_ok=True); open(_path(store), 'wb').write(_box().encrypt(json.dumps(d).encode()))
def forget(store):
    if os.path.exists(_path(store)): os.remove(_path(store))
def _client(s=''):
    from telethon import TelegramClient
    from telethon.sessions import StringSession
    return TelegramClient(StringSession(s), int(os.environ['TG_API_ID']), os.environ['TG_API_HASH'].strip(), device_model='SmartMoney bot', app_version='1.0', connection_retries=3, request_retries=2, flood_sleep_threshold=0)

async def _call(store, user):
    from telethon import errors, events
    from telethon.tl import functions as F, types as T
    d = load(store)
    if not d: return 'nologin', ''
    c = _client(d['s']); over = asyncio.Event(); how = ['missed']; me = [None]; early = {}
    try:
        await c.connect()
        if not await c.is_user_authorized(): forget(store); return 'nologin', 'Telegram скасував вхід'
        async def upd(u):
            p = u.phone_call
            if me[0] is None: early[getattr(p, 'id', 0)] = p; return
            see(p)
        def see(p):
            if getattr(p, 'id', None) != me[0]: return
            if isinstance(p, T.PhoneCallAccepted): how[0] = 'answered'; over.set()
            elif isinstance(p, T.PhoneCallDiscarded): how[0] = 'rejected' if not isinstance(p.reason, T.PhoneCallDiscardReasonMissed) else 'missed'; me[0] = 0; over.set()
        c.add_event_handler(upd, events.Raw(T.UpdatePhoneCall))
        who = await c.get_input_entity('@' + user); dh = await c(F.messages.GetDhConfigRequest(version=0, random_length=256)); p = int.from_bytes(dh.p, 'big')
        ga = pow(dh.g, int.from_bytes(secrets.token_bytes(256), 'big') % (p - 2) + 1, p).to_bytes(256, 'big')
        r = await c(F.phone.RequestCallRequest(user_id=who, g_a_hash=hashlib.sha256(ga).digest(), random_id=secrets.randbelow(2**31 - 1), protocol=T.PhoneCallProtocol(min_layer=65, max_layer=92, udp_p2p=True, udp_reflector=True, library_versions=['5.0.0', '4.0.0', '3.0.0', '2.7.7', '2.4.4'])))
        q = r.phone_call; me[0] = q.id
        if q.id in early: see(early[q.id])
        try: await asyncio.wait_for(over.wait(), RING)
        except asyncio.TimeoutError: pass
        if me[0]:                                # still ringing or picked up: end it
            try: await c(F.phone.DiscardCallRequest(peer=T.InputPhoneCall(q.id, q.access_hash), duration=0, connection_id=0, reason=T.PhoneCallDiscardReasonHangup() if how[0] == 'answered' else T.PhoneCallDiscardReasonMissed()))
            except errors.RPCError: pass
        d['s'] = c.session.save(); _save(store, d); return 'ok', how[0]
    except errors.UserPrivacyRestrictedError: return 'bad', 'приватність: у головному акаунті Налаштування → Конфіденційність → Дзвінки постав «Усі»'
    except errors.UserIsBlockedError: return 'bad', 'головний акаунт заблокував другий'
    except errors.FloodWaitError as e: return 'bad', f'Telegram просить другий акаунт зачекати {e.seconds} с'
    except (errors.AuthKeyError, errors.UnauthorizedError) as e: forget(store); return 'nologin', type(e).__name__
    except (errors.UsernameInvalidError, errors.UsernameNotOccupiedError, ValueError): return 'bad', f'не знайшов @{user}'
    except errors.RPCError as e: return 'bad', f'{type(e).__name__} {e.message}'[:200]
    finally: await c.disconnect()

async def _link(store, owner, show, tell):
    """show(png) -> shows a new code instead of the old one, show(None) removes it"""
    import qrcode, datetime
    from telethon import errors, events
    from telethon.tl import functions as F, types as T
    c = _client(); ok = False; seen = asyncio.Event(); loop = asyncio.get_running_loop()
    async def upd(_): seen.set()
    ask = F.auth.ExportLoginTokenRequest(api_id=int(os.environ['TG_API_ID']), api_hash=os.environ['TG_API_HASH'].strip(), except_ids=[])
    try:
        await c.connect(); c.add_event_handler(upd, events.Raw(T.UpdateLoginToken)); old = None; n = 0
        while n < QRS + 1:
            try:                                 # the same request gives a new code, or says that the last one was accepted: so the login is noticed even when the update was lost
                r = await c(ask); print('link:', type(r).__name__)
                if isinstance(r, T.auth.LoginTokenMigrateTo): await c._switch_dc(r.dc_id); r = await c(F.auth.ImportLoginTokenRequest(r.token)); print('link:', type(r).__name__)
                if isinstance(r, T.auth.LoginTokenSuccess): ok = True; break
            except errors.SessionPasswordNeededError:
                w = os.environ.get('TG2_PASS', '')
                if not w: tell('🔑 Код прийнято, але на другому акаунті стоїть хмарний пароль. Додай його в секрети GitHub як TG2_PASS (у чат не пиши), перезапусти бота і підключи ще раз.'); return False
                await c.sign_in(password=w); ok = True; break
            if n == QRS: break
            if r.token != old:
                old = r.token; n += 1; b = io.BytesIO(); qrcode.make('tg://login?token=' + base64.urlsafe_b64encode(r.token).decode().rstrip('='), box_size=9, border=4).save(b, format='PNG'); await loop.run_in_executor(None, show, b.getvalue())
            left = (r.expires - datetime.datetime.now(datetime.timezone.utc)).total_seconds(); seen.clear()
            try: await asyncio.wait_for(seen.wait(), min(35, max(2, left)))
            except asyncio.TimeoutError: pass
        if not ok: tell('🔑 Код не відсканували. Натисни «Підключити» ще раз.'); return False
        u = await c.get_me()
        if str(u.id) == str(owner): await c.log_out(); tell('🔑 Ти відсканував код з головного акаунта, а він не може дзвонити сам собі. Я з нього вийшов. Відскануй з другого.'); return False
        _save(store, dict(s=c.session.save(), name=u.username or u.first_name or 'другий акаунт')); return True
    except errors.PasswordHashInvalidError: tell('🔑 TG2_PASS не підійшов. Виправ секрет і перезапусти бота.'); return False
    except errors.PhoneNumberUnoccupiedError: tell('🔑 Такого акаунта немає.'); return False
    except errors.RPCError as e: tell(f'🔑 Telegram відмовив: {type(e).__name__}. ' + ('Перевір TG_API_ID і TG_API_HASH.' if 'ApiId' in type(e).__name__ else '')); return False
    finally:
        show(None); await c.disconnect()

def _run(coro, limit):
    async def go(): return await asyncio.wait_for(coro, limit)
    return asyncio.run(go())
def call(store, user):
    """-> (state, detail); state: ok (missed, rejected, answered), nologin, bad"""
    with LOCK:
        try: return _run(_call(store, user), RING + 60)
        except Exception as e: return 'bad', type(e).__name__
def link(store, owner, show, tell):
    if not LOCK.acquire(blocking=False): tell('🔑 Зачекай, другий акаунт зараз зайнятий.'); return False
    try: return _run(_link(store, owner, show, tell), 40 * QRS)
    except Exception as e: tell('🔑 Не вийшло: ' + type(e).__name__ + '. Спробуй ще раз; якщо повториться, скинь мені цей рядок.'); return False
    finally: LOCK.release()
def unlink(store):
    """ends the login in Telegram and removes the file"""
    async def go():
        d = load(store); c = _client(d['s'])
        try: await c.connect(); await c.log_out()
        finally: await c.disconnect()
    with LOCK:
        try:
            if load(store): _run(go(), 40)
        except Exception as e: print('unlink:', type(e).__name__)
        forget(store)
