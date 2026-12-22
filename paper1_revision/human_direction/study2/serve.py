#!/usr/bin/env python3
"""Human direction study: labelling server (design: reviews/icml_v22_20261209/human_study_design.md).

    python3 serve.py            # this computer only: http://localhost:8766
    python3 serve.py --lan      # also reachable from other devices on the home network (prints the address)

Serves site/ (page + clips with random ids). The key (key/) is never served. Answers are appended to
labels/answers.jsonl (one JSON line per answer; a later answer to the same item by the same person replaces it).

Assignment (fixed in advance):
  * each person first does the 10 practice clips (real footage, with feedback; not scored);
  * the 30 check clips (real footage, unannounced) are mixed in at one in every 6 items until all 30 are done;
  * every rollout window needs one primary label; windows of the 200 shared rollouts also need a second label;
  * the three primary windows of a rollout go to three different people; the three second labels likewise, and a
    second label never comes from the window's primary labeller. Where possible nobody labels two windows of one
    rollout in any role (relaxed only when nothing else is left for that person);
  * among the eligible items the next one is drawn at random (seeded by person and count);
  * a person whose sign accuracy on the moving axes of the check clips answered so far is below 80%, once at least
    10 are answered, is excluded: their rollout labels are set aside and those windows go back into the pool;
  * F (face) on a rollout window withdraws that window for everyone; it is reported, not relabelled.
"""
import csv, hashlib, json, os, random, socket, sys, threading, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
SITE, KEY = HERE / 'site', HERE / 'key'
LAB = Path(os.environ.get('HD_LABELS', HERE / 'labels')); LAB.mkdir(exist_ok=True)
ANS = LAB / 'answers.jsonl'
PORT = int(os.environ.get('HD_PORT', 8766))
RESERVE_S, ANCHOR_EVERY, ANCHOR_PASS = 900, 6, 0.80
LOCK = threading.Lock()

items = {r['id']: r for r in csv.DictReader(open(KEY / 'items.csv'))}
for r in items.values():
    r['rollout'] = (r['model'], r['scene']); r['shared'] = r['shared'] == 'True'
# sample: the rollouts in target_rollouts.csv get primary labels and those in target_second.csv get second labels
if (KEY / 'target_rollouts.csv').exists():
    TGT = {(r['model'], r['scene']) for r in csv.DictReader(open(KEY / 'target_rollouts.csv'))}
    TGT2 = {(r['model'], r['scene']) for r in csv.DictReader(open(KEY / 'target_second.csv'))}
    for r in items.values():
        r['in_primary'] = r['rollout'] in TGT; r['shared'] = r['rollout'] in TGT2
else:
    for r in items.values(): r['in_primary'] = True
anchors = {r['id']: r for r in csv.DictReader(open(KEY / 'anchors.csv'))}
PRACTICE = sorted(i for i, r in anchors.items() if r['kind'] == 'practice')
CHECK = sorted(i for i, r in anchors.items() if r['kind'] == 'anchor')
answers = {}      # (who, id) -> record
order = []        # (who, id) in answer order
reserved = {}     # (id, role) -> (who, t)
def ignored_face(a, prev):
    """A face skip on a clip the same person had already answered is ignored; the earlier answer stands."""
    return a.get('q1') == 'face' and prev is not None and prev.get('q1') != 'face'

if ANS.exists():
    for line in open(ANS):
        if line.strip():
            a = json.loads(line); k = (a['who'], a['id'])
            if ignored_face(a, answers.get(k)): continue
            if k not in answers: order.append(k)
            answers[k] = a

def sgn_q1(v): return {'1': -1, '2': -1, '3': 0, '4': 1, '5': 1}.get(v)   # backward - / forward +
def sgn_q2(v): return {'1': -1, '2': -1, '3': 0, '4': 1, '5': 1}.get(v)   # left - / right +

def done_by(who): return [i for (w, i) in order if w == who]

MIN_CHECKS = 10

def check_accuracy(who):
    """Sign accuracy on the moving axes of the check clips answered so far; None until MIN_CHECKS are answered."""
    hit = n = m = 0
    for i in CHECK:
        a = answers.get((who, i))
        if not a: continue
        m += 1; r = anchors[i]
        for truth, got in ((int(r['thr']), sgn_q1(a['q1'])), (int(r['turn']), sgn_q2(a['q2']))):
            if truth != 0:
                n += 1; hit += (got == truth)
    return hit / n if m >= MIN_CHECKS and n else None

def excluded(who):
    acc = check_accuracy(who)
    return acc is not None and acc < ANCHOR_PASS

def state():
    """Valid labels per (item, role): role -> who, from non-excluded people; withdrawn windows."""
    excl = {w for w in {w for (w, _) in order} if excluded(w)}
    lab, withdrawn = {}, set()
    for (w, i) in order:                                    # first valid labeller of a window and role keeps it
        a = answers[(w, i)]
        if i not in items: continue
        if a.get('q1') == 'face': withdrawn.add(i)
        if w in excl: continue
        lab.setdefault((i, a['role']), w)
    return lab, withdrawn, excl

def eligible(who, lab, withdrawn, strict):
    now = time.time()
    taken = {k for k, (w, t) in reserved.items() if now - t < RESERVE_S and w != who}
    mine = {}   # rollout -> set of (window id, role) this person has (labelled or reserved)
    for (i, role), w in lab.items():
        if w == who: mine.setdefault(items[i]['rollout'], set()).add((i, role))
    for (i, role), (w, t) in reserved.items():
        if w == who and now - t < RESERVE_S and i in items: mine.setdefault(items[i]['rollout'], set()).add((i, role))
    out = []
    for i, r in items.items():
        if i in withdrawn: continue
        roles = (['primary'] if r['in_primary'] else []) + (['second'] if r['shared'] else [])
        have = mine.get(r['rollout'], set())
        for role in roles:
            if (i, role) in lab or (i, role) in taken or (i, role) in have: continue
            if strict and have: continue
            if any(role == ro for (_, ro) in have): continue            # one window per role per person per rollout
            other = 'second' if role == 'primary' else 'primary'
            if lab.get((i, other)) == who or (i, other) in have: continue
            out.append((i, role))
    return out

def next_for(who):
    d = done_by(who)
    for p in PRACTICE:
        if p not in d: return dict(id=p, kind='practice', n=len(PRACTICE), i=PRACTICE.index(p) + 1)
    if excluded(who): return dict(kind='finished', reason='checks')
    now = time.time()
    for (i, role), (w, t) in sorted(reserved.items(), key=lambda kv: kv[1][1]):   # unanswered clip already handed out
        if w == who and now - t < RESERVE_S and (who, i) not in answers:
            reserved[(i, role)] = (who, now)
            return dict(id=i, kind='task', done=len([x for x in d if x not in PRACTICE]))
    lab, withdrawn, _ = state()
    real_done = [i for i in d if i not in PRACTICE]
    left_checks = [c for c in CHECK if c not in d]
    since = 0
    for i in reversed(real_done):
        if i in CHECK: break
        since += 1
    rng = random.Random(int(hashlib.sha256(f'{who}|{len(d)}'.encode()).hexdigest(), 16) % 2**32)
    if left_checks and (since >= ANCHOR_EVERY - 1 or not real_done):
        c = rng.choice(left_checks); reserved[(c, 'anchor')] = (who, time.time())
        return dict(id=c, kind='task', done=len(real_done))
    # prefer the eligible window whose rollout has the most windows already labelled or handed out in that role
    now = time.time(); filled = {}
    for (i, role) in list(lab) + [k for k, (w, t) in reserved.items() if now - t < RESERVE_S and k[0] in items]:
        filled[(items[i]['rollout'], role)] = filled.get((items[i]['rollout'], role), 0) + 1
    for strict in (True, False):
        el = eligible(who, lab, withdrawn, strict)
        if el:
            top = max(filled.get((items[i]['rollout'], role), 0) for i, role in el)
            el = [(i, role) for i, role in el if filled.get((items[i]['rollout'], role), 0) == top]
            i, role = rng.choice(sorted(el)); reserved[(i, role)] = (who, time.time())
            return dict(id=i, kind='task', done=len(real_done))
    if left_checks:
        c = rng.choice(left_checks); reserved[(c, 'anchor')] = (who, time.time())
        return dict(id=c, kind='task', done=len(real_done))
    return dict(kind='finished', reason='all done')

def role_of(who, i):
    if i in PRACTICE: return 'practice'
    if i in CHECK: return 'anchor'
    a = answers.get((who, i))
    if a: return a['role']
    for role in ('primary', 'second'):
        w = reserved.get((i, role))
        if w and w[0] == who: return role
    return None

def record(who, i, q1, q2, ms):
    role = role_of(who, i)
    if role is None: return None
    a = dict(who=who, id=i, role=role, q1=q1, q2=q2, ms=ms, ts=time.strftime('%Y-%m-%dT%H:%M:%S'))
    k = (who, i)
    if ignored_face(a, answers.get(k)):
        with open(ANS, 'a') as f: f.write(json.dumps(a) + '\n')     # kept in the raw log, ignored on load
        return answers[k]
    if k not in answers: order.append(k)
    answers[k] = a; reserved.pop((i, role), None)
    with open(ANS, 'a') as f: f.write(json.dumps(a) + '\n'); f.flush(); os.fsync(f.fileno())
    return a

def words(thr, turn):
    t = {1: 'moving forward', -1: 'moving backward', 0: 'not moving forward or backward'}[thr]
    y = {1: 'turning right', -1: 'turning left', 0: 'not turning'}[turn]
    return f'{t}, {y}'

def status():
    lab, withdrawn, excl = state()
    need = sum(r['in_primary'] + r['shared'] for r in items.values())
    people = {}
    for (w, i) in order:
        p = people.setdefault(w, dict(answered=0, rollout_windows=0, checks=0, median_s=None, ms=[]))
        p['answered'] += 1; a = answers[(w, i)]
        if i in items: p['rollout_windows'] += 1
        if i in CHECK: p['checks'] += 1
        if i not in PRACTICE and a.get('ms'): p['ms'].append(a['ms'])
    for w, p in people.items():
        ms = sorted(p.pop('ms')); p['median_s'] = round(ms[len(ms) // 2] / 1000, 1) if ms else None
        acc = check_accuracy(w); p['check_accuracy'] = None if acc is None else round(acc, 3); p['excluded'] = w in excl
    return dict(labels_needed=need, labels_valid=len(lab), windows_withdrawn_face=len(withdrawn), people=people)

class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=str(SITE), **k)
    def log_message(self, *a): pass
    def js(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header('Content-Type', 'application/json'); self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query); who = (q.get('who') or [''])[0].strip().lower()[:24]
        if u.path == '/next':
            if not who: return self.js({'error': 'name'}, 400)
            with LOCK: return self.js(next_for(who))
        if u.path == '/people':
            with LOCK: return self.js(sorted({w for (w, _) in order}))
        if u.path == '/status':
            with LOCK: return self.js(status())
        return super().do_GET()
    def do_POST(self):
        u = urlparse(self.path)
        if u.path != '/answer': return self.send_error(404)
        b = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        who = str(b.get('who', '')).strip().lower()[:24]; i = str(b.get('id', ''))
        q1, q2 = str(b.get('q1', '')), str(b.get('q2', ''))
        if not who or not (q1 == 'face' or (q1 in '12345U' and q2 in '12345U' and q1 and q2)): return self.js({'error': 'bad'}, 400)
        with LOCK:
            a = record(who, i, q1, q2, int(b.get('ms') or 0))
            if a is None: return self.js({'error': 'not assigned'}, 409)
            out = {'ok': True}
            if i in PRACTICE:
                r = anchors[i]; out['truth'] = words(int(r['thr']), int(r['turn']))
                out['correct'] = [sgn_q1(q1) == int(r['thr']), sgn_q2(q2) == int(r['turn'])]
            return self.js(out)

if __name__ == '__main__':
    host = '0.0.0.0' if '--lan' in sys.argv else '127.0.0.1'
    srv = ThreadingHTTPServer((host, PORT), H)
    addr = f'http://localhost:{PORT}'
    if host == '0.0.0.0':
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try: s.connect(('10.255.255.255', 1)); addr += f'  and  http://{s.getsockname()[0]}:{PORT}'
        except OSError: pass
        finally: s.close()
    print(f'Labelling at {addr}   (answers: {ANS}; progress: {addr.split()[0]}/status)   Ctrl+C to stop')
    srv.serve_forever()
