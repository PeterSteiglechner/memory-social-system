#!/usr/bin/env python
"""
Hand-review dashboard for the Simoiu et al. (2019) numeric answers.
    python review_dashboard.py [--conds "Control,Most recent,Consensus"] [--port 8765]
Outputs in review/: review_state.json (autosaved), manual_flags.csv, manual_groups.csv
row_id = position in answers.csv (add the same id in the cleaning script).
"""
import argparse, itertools, json, math, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

DATA = "wisdom-of-crowds-master/data/original"
OUT = "review"
STATE_FILE = f"{OUT}/review_state.json"
COND_ORDER = ["Control", "Most recent", "Consensus", "Most confident"]
LOCK = threading.Lock()
STATE = {"groups": {}}
GROUPS, META, TASKS, RID = {}, [], {}, {}


# ------------------------------------------------------------ helpers
def fmt(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "–"
    return str(int(x)) if x.is_integer() and abs(x) < 1e15 else f"{x:.10g}"


def parse_cues(raw):
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    try:
        v = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return [float(v)]
    if isinstance(v, list):
        try:
            return [float(c) for c in v]
        except (TypeError, ValueError):
            return None
    return None


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def looks_concat(y, cues):
    """answer's digits == concatenated cue digits (e.g. cues [1,2,3] -> 123)"""
    if not cues or len(cues) < 2:
        return False
    s = [fmt(c).lstrip("-") for c in cues]
    target = fmt(y).lstrip("-")
    if len(target) < 3:
        return False
    return any("".join(p) == target for r in range(2, len(s) + 1) for p in itertools.permutations(s, r))


def row_chips(cond, y, cues, prev, all_y, tmed):
    """(code, tooltip, severity) severity: e = probably broken, w = suspicious, i = info"""
    ch = []
    if cond == "Most recent":
        if cues is None:
            if len(prev)>3:
                ch.append(("nocue", "no cue although earlier answers exist", "e"))
        else:
            exp = prev[-3:]
            if len(cues) != len(exp) or any(not close(a, b) for a, b in zip(sorted(cues), sorted(exp))):
                found = all(any(close(c, p) for p in all_y) for c in cues)
                ch.append(("ord?", "cues differ from the 3 previous answers in time order", "w") if found
                          else ("cue?", "a cue is not an answer of this chain", "e"))
    elif cond == "Consensus":
        if cues is None:
            if len(prev)>3:
                ch.append(("nocue", "no cue although earlier answers exist", "e"))
        elif prev and not close(cues[0], float(np.median(prev)), 1e-2):
            ch.append(("cue≠med", "cue differs from median of previous answers", "w"))
    if cues:
        if close(y, float(np.median(cues))):
            ch.append(("=", "copy of the median cue", "i"))
        elif any(close(y, c) for c in cues):
            ch.append(("=1", "copy of one cue (not the median)", "i"))
        if looks_concat(y, cues):
            ch.append(("cat", "answer = concatenated cue digits", "e"))
    if tmed and tmed > 0:
        if y <= 0:
            ch.append(("≤0", "non-positive answer", "e"))
        elif 1000 <= tmed <= 2100 and y < 100:
            ch.append(("yr?", "two-digit year?", "e"))
        else:
            r = math.log10(y / tmed)
            if abs(r) >= 1:
                ch.append((f"10^{int(round(r)):+d}", f"{y / tmed:.3g}x task median", "e" if abs(r) >= 2 else "w"))
    return ch


# ------------------------------------------------------------ data
def load(conds):
    answers = pd.read_csv(f"{DATA}/answers.csv")
    answers["row_id"] = np.arange(len(answers))
    tasks = pd.read_csv(f"{DATA}/tasks.csv")
    domains = pd.read_csv(f"{DATA}/domains.csv")
    users = pd.read_csv(f"{DATA}/users.csv").rename(columns={"experimental_condition": "cond"})
    tasks = tasks.merge(domains[["domain_id", "domain_name", "answer_type"]], on="domain_id", how="left")
    tcols = ["prompt", "correct_answer", "domain_name", "answer_type"]
    a = (answers.drop(columns=[c for c in tcols + ["cond"] if c in answers], errors="ignore")
         .merge(tasks[["task_id"] + tcols], on="task_id", how="left")
         .merge(users[["user_id", "cond"]], on="user_id", how="left"))
    a = a[(a.task_id != 10752) & (a.answer_type == "open-ended")].dropna(subset=["answer", "cond"]).copy()
    a["answer"] = pd.to_numeric(a["answer"], errors="coerce")
    print(f"dropped {int(a.answer.isna().sum())} non-numeric answers")
    a = a.dropna(subset=["answer"])
    a["start_time"] = pd.to_datetime(a["start_time"], errors="coerce")

    tmed = {}
    for tid, g in a.groupby("task_id"):
        c = g.loc[g.cond == "Control", "answer"]
        tmed[tid] = float((c if len(c) >= 10 else g["answer"]).median())
    a["tmed"] = a.task_id.map(tmed)

    a = a[a.cond.isin(conds)].copy()
    a["cond"] = pd.Categorical(a["cond"], [c for c in COND_ORDER if c in conds], ordered=True)
    a = a.sort_values(["domain_name", "task_id", "cond", "start_time", "row_id"])

    groups, meta = {}, []
    for (dom, tid, cond), g in a.groupby(["domain_name", "task_id", "cond"], sort=False, observed=True):
        key = f"{int(tid)}|{cond}"
        groups[key] = g
        meta.append(dict(key=key, task_id=int(tid), cond=str(cond), domain=dom, n=len(g)))
    info = {int(r.task_id): dict(prompt=str(r.prompt), truth=r.correct_answer)
            for r in a.drop_duplicates("task_id").itertuples()}
    rid = dict(zip(a.row_id.astype(int), a.user_id.astype(str)))
    return groups, meta, info, rid


def state_of(key):
    s = STATE["groups"].get(key, {})
    return dict(flags=s.get("flags", {}), reviewed=bool(s.get("reviewed")),
                bad=bool(s.get("bad")), note=s.get("note", ""))


def group_payload(key):
    g = GROUPS[key]
    tid, cond = int(key.split("|")[0]), key.split("|", 1)[1]
    all_y = g["answer"].tolist()
    prev, rows = [], []
    for r in g.itertuples():
        cues = parse_cues(r.cues)
        cue_str = ", ".join(fmt(c) for c in cues) if cues is not None else ("" if pd.isna(r.cues) else str(r.cues))
        rows.append(dict(id=int(r.row_id), y=fmt(r.answer), c=cue_str,
                         chips=row_chips(cond, r.answer, cues, prev, all_y, r.tmed),
                         u=str(r.user_id), t="" if pd.isna(r.start_time) else str(r.start_time)[:19]))
        prev.append(r.answer)
    info = TASKS[tid]
    return dict(key=key, task_id=tid, cond=cond, domain=g["domain_name"].iloc[0], prompt=info["prompt"],
                truth=fmt(info["truth"]), median=fmt(float(np.median(all_y))), n=len(rows),
                rows=rows, **state_of(key))


def export_csv():
    flags, groups = [], []
    for key, s in STATE["groups"].items():
        tid, cond = key.split("|", 1)
        groups.append(dict(task_id=int(tid), cond=cond, reviewed=bool(s.get("reviewed")),
                           bad=bool(s.get("bad")), n_flags=len(s.get("flags", {})), note=s.get("note", "")))
        for rid, f in s.get("flags", {}).items():
            flags.append(dict(row_id=int(rid), user_id=RID.get(int(rid)), task_id=int(tid),
                              cond=cond, flag="drop" if f == 1 else "check"))
    pd.DataFrame(flags, columns=["row_id", "user_id", "task_id", "cond", "flag"]).to_csv(f"{OUT}/manual_flags.csv", index=False)
    pd.DataFrame(groups, columns=["task_id", "cond", "reviewed", "bad", "n_flags", "note"]).to_csv(f"{OUT}/manual_groups.csv", index=False)


def save_state():
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(STATE, f)
    os.replace(tmp, STATE_FILE)
    export_csv()


# ------------------------------------------------------------ server
class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, HTML, "text/html; charset=utf-8")
        if u.path == "/api/meta":
            with LOCK:
                out = []
                for m in META:
                    s = STATE["groups"].get(m["key"], {})
                    out.append(dict(m, reviewed=bool(s.get("reviewed")), bad=bool(s.get("bad")),
                                    nflag=len(s.get("flags", {}))))
            return self._send(200, json.dumps(out))
        if u.path == "/api/group":
            key = parse_qs(u.query)["key"][0]
            with LOCK:
                return self._send(200, json.dumps(group_payload(key)))
        self._send(404, "{}")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, "{}")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with LOCK:
            STATE["groups"][body["key"]] = dict(flags=body["flags"], reviewed=body["reviewed"],
                                                bad=body["bad"], note=body["note"])
            save_state()
        self._send(200, "{}")

    def log_message(self, *a):
        pass


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Answer review</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:12px/18px system-ui,-apple-system,"Segoe UI",sans-serif;background:#f6f6f4;color:#222;user-select:none}
input{user-select:text}
#top{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #bbb;padding:5px 10px}
#prompt{font-size:14px;font-weight:600}
#meta{color:#444}
#bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:3px;color:#555}
#note{width:240px;font-size:12px}
#jtask{width:70px;font-size:12px}#jdom{width:210px;font-size:11px}
button{font-size:11px;padding:1px 7px;cursor:pointer}
.badge{padding:0 6px;border-radius:8px;font-size:11px;margin-left:4px}
.b-ok{background:#c9ecc9}.b-bad{background:#f4b6b6}
#grid{display:grid;grid-auto-flow:column;column-gap:14px;padding:4px 10px}
.row{display:grid;grid-template-columns:14px 24px 76px 1fr auto;column-gap:5px;height:18px;align-items:center;
     white-space:nowrap;overflow:hidden;cursor:pointer;border-bottom:1px solid #e6e6e6;padding:0 3px}
.row:hover{background:#e8eefc}
.box{width:12px;height:12px;border:1px solid #888;border-radius:2px;background:#fff;font-size:10px;line-height:10px;text-align:center}
.i{color:#999;text-align:right}
.a{font-weight:600;text-align:right;font-variant-numeric:tabular-nums}
.c{color:#666;overflow:hidden;text-overflow:ellipsis}
.chip{font-size:10px;line-height:13px;padding:0 4px;margin-left:2px;border-radius:3px;display:inline-block}
.s-e{background:#e44;color:#fff}.s-w{background:#f0a63c}.s-i{background:#ddd;color:#555}
.f1{background:#ffc9c9}.f1 .box{background:#d33;border-color:#a00;color:#fff}
.f2{background:#ffe7a8}.f2 .box{background:#e89a1a;border-color:#a60;color:#fff}
.sus .i{color:#d33;font-weight:700}
#help{color:#999;font-size:11px}
</style></head><body>
<div id="top">
  <div id="prompt"></div>
  <div id="meta"></div>
  <div id="bar">
    <button id="prev">← prev</button><button id="next">next →</button>
    <button id="unrev">next unreviewed (u)</button><button id="done">✓ reviewed + next (Enter)</button>
    <label><input type="checkbox" id="bad"> whole chain bad (x)</label>
    <input type="text" id="note" placeholder="note (optional)">
    <input type="text" id="jtask" placeholder="task id (/)"><button id="jgo">go</button>
<select id="jdom"></select>
    <span id="status"></span><span id="filters"></span>
    <span id="help">click = drop · click again = check · again = clear · shift-click = range ·
      a = drop all red-chip rows · z = clear page</span>
  </div>
</div>
<div id="grid"></div>
<script>
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let META = [], VIS = [], pos = 0, G = null, last = null, dirty = false, timer = null;

async function init(){
  META = await (await fetch('/api/meta')).json();
  fillDomains();
  const conds = [...new Set(META.map(m => m.cond))];
  $('#filters').innerHTML = conds.map(c => `<label><input type="checkbox" class="cf" value="${c}" checked> ${c}</label>`).join(' ')
      + ' <label><input type="checkbox" id="onlyun"> only unreviewed</label>';
  document.querySelectorAll('.cf,#onlyun').forEach(e => e.onchange = applyFilter);
  await applyFilter();
  if (VIS.length && VIS[0].reviewed) await nextUnreviewed();
}
function computeVIS(){
  const on = new Set([...document.querySelectorAll('.cf')].filter(e => e.checked).map(e => e.value));
  const only = $('#onlyun').checked, cur = G ? G.key : null;
  VIS = META.filter(m => on.has(m.cond) && (!only || !m.reviewed || m.key === cur));
}
async function applyFilter(){
  computeVIS();
  if (!VIS.length){ $('#grid').innerHTML = '<p style="padding:20px">nothing to show</p>'; return; }
  const cur = G ? G.key : null, p = VIS.findIndex(m => m.key === cur);
  await show(p >= 0 ? p : 0);
}
// first page matching pred (preferring prefer); if the filters hide it, reset them and retry
function findPos(pred, prefer){
  for (let pass = 0; pass < 2; pass++){
    if (pass === 1){
      document.querySelectorAll('.cf').forEach(e => e.checked = true);
      $('#onlyun').checked = false; computeVIS();
    }
    const c = VIS.map((m, i) => [m, i]).filter(([m]) => pred(m));
    if (c.length) return (c.find(([m]) => prefer(m)) || c[0])[1];
  }
  return -1;
}
function fillDomains(){
  const sel = $('#jdom'), doms = [...new Set(META.map(m => m.domain))];
  sel.innerHTML = doms.map(d => {
    const ms = META.filter(m => m.domain === d), r = ms.filter(m => m.reviewed).length;
    return `<option value="${esc(d)}">${esc(d)} (${r}/${ms.length})</option>`;
  }).join('');
  if (G) sel.value = G.domain;
}
async function jumpTask(){
  const el = $('#jtask'), t = parseInt(el.value, 10);
  const p = isNaN(t) ? -1 : findPos(m => m.task_id === t, m => G && m.cond === G.cond);
  el.style.background = p < 0 ? '#fcc' : '';
  if (p >= 0) await show(p);
}
async function show(p){
  if (G && dirty) await save();
  pos = Math.max(0, Math.min(VIS.length - 1, p));
  G = await (await fetch('/api/group?key=' + encodeURIComponent(VIS[pos].key))).json();
  last = null; render();
}
function render(){
  $('#prompt').textContent = G.prompt;
  $('#meta').innerHTML = `${esc(G.domain)} · task ${G.task_id} · <b>${G.cond}</b> · truth = <b>${G.truth}</b> · median answer = ${G.median} · n = ${G.n}`;
  $('#bad').checked = G.bad; $('#note').value = G.note || '';
  const grid = $('#grid'); grid.innerHTML = '';
  const avail = innerHeight - $('#top').offsetHeight - 16;
  const R = Math.min(G.rows.length, Math.max(8, Math.floor(avail / 19)));
  const nc = Math.ceil(G.rows.length / R);
  grid.style.gridTemplateRows = `repeat(${R}, 18px)`;
  grid.style.gridTemplateColumns = `repeat(${nc}, minmax(0,1fr))`;
  const frag = document.createDocumentFragment();
  G.rows.forEach((r, i) => {
    const d = document.createElement('div');
    d.className = 'row'; d.dataset.i = i;
    d.title = `row_id ${r.id} · user ${r.u} · ${r.t}`;
    d.innerHTML = `<span class="box"></span><span class="i">${i+1}</span><span class="a">${esc(r.y)}</span>`
      + `<span class="c" title="${esc(r.c)}">${esc(r.c)}</span>`
      + `<span>${r.chips.map(c => `<span class="chip s-${c[2]}" title="${esc(c[1])}">${esc(c[0])}</span>`).join('')}</span>`;
    frag.appendChild(d);
  });
  grid.appendChild(frag);
  G.rows.forEach((_, i) => paint(i));
  status();
}
function paint(i){
  const el = $('#grid').children[i], f = G.flags[G.rows[i].id] || 0;
  el.classList.toggle('f1', f === 1); el.classList.toggle('f2', f === 2);
  el.classList.toggle('sus', G.rows[i].chips.some(c => c[2] === 'e'));
  el.firstChild.textContent = f === 1 ? '✗' : f === 2 ? '?' : '';
}
function status(){
    fillDomains();
  const rev = META.filter(m => m.reviewed).length;
  $('#status').innerHTML = `<b>${pos+1}/${VIS.length}</b> · reviewed ${rev}/${META.length} · flags here: ${Object.keys(G.flags).length}`
    + (G.reviewed ? '<span class="badge b-ok">reviewed</span>' : '') + (G.bad ? '<span class="badge b-bad">chain bad</span>' : '');
}
function payload(){ return JSON.stringify({key:G.key, flags:G.flags, reviewed:G.reviewed, bad:G.bad, note:G.note}); }
async function save(){
  clearTimeout(timer); dirty = false;
  await fetch('/api/save', {method:'POST', body:payload()});
  const m = META.find(m => m.key === G.key);
  Object.assign(m, {reviewed:G.reviewed, bad:G.bad, nflag:Object.keys(G.flags).length});
  status();
}
function touch(){ dirty = true; clearTimeout(timer); timer = setTimeout(save, 400); status(); }
function setFlag(i, v){ const id = G.rows[i].id; if (v) G.flags[id] = v; else delete G.flags[id]; paint(i); }

$('#grid').addEventListener('click', e => {
  const row = e.target.closest('.row'); if (!row) return;
  const i = +row.dataset.i, nxt = ((G.flags[G.rows[i].id] || 0) + 1) % 3;
  const [a, b] = (e.shiftKey && last !== null) ? [Math.min(i, last), Math.max(i, last)] : [i, i];
  for (let j = a; j <= b; j++) setFlag(j, nxt);
  last = i; touch();
});
async function nextUnreviewed(){
  for (let k = 1; k <= VIS.length; k++){
    const p = (pos + k) % VIS.length;
    if (!VIS[p].reviewed){ await show(p); return; }
  }
}
async function done(){ G.reviewed = true; dirty = true; await show(pos + 1); }
$('#bad').onchange = e => { G.bad = e.target.checked; touch(); };
$('#note').oninput = e => { G.note = e.target.value; touch(); };
$('#prev').onclick = () => show(pos - 1);
$('#next').onclick = () => show(pos + 1);
$('#unrev').onclick = nextUnreviewed;
$('#done').onclick = done;
$('#jgo').onclick = jumpTask;
$('#jdom').onchange = async e => {
  const d = e.target.value;
  e.target.blur();
  const p = findPos(m => m.domain === d, m => !m.reviewed);
  if (p >= 0) await show(p);
};
addEventListener('resize', () => G && render());
addEventListener('beforeunload', () => { if (G && dirty) navigator.sendBeacon('/api/save', payload()); });
addEventListener('keydown', async e => {
  if (e.target.tagName === 'INPUT' && e.target.type === 'text'){
    if (e.key === 'Enter'){ if (e.target.id === 'jtask') await jumpTask(); e.target.blur(); }
    else if (e.key === 'Escape') e.target.blur();
    return;
  }
  if (e.target.tagName === 'SELECT') return;     // arrow keys must not page while the dropdown is focused
  if (e.key === '/'){ e.preventDefault(); $('#jtask').focus(); $('#jtask').select(); return; }
  if (!G) return;
  if (e.key === 'Enter'){ e.preventDefault(); await done(); }
  else if (e.key === 'ArrowRight') await show(pos + 1);
  else if (e.key === 'ArrowLeft') await show(pos - 1);
  else if (e.key === 'u') await nextUnreviewed();
  else if (e.key === 'x'){ G.bad = !G.bad; $('#bad').checked = G.bad; touch(); }
  else if (e.key === 'a'){ G.rows.forEach((r, i) => { if (r.chips.some(c => c[2] === 'e') && !G.flags[r.id]) setFlag(i, 1); }); touch(); }
  else if (e.key === 'z'){ G.flags = {}; G.rows.forEach((_, i) => paint(i)); touch(); }
});
init();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(COND_ORDER))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    GROUPS, META, TASKS, RID = load([c.strip() for c in args.conds.split(",")])
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            STATE.update(json.load(f))
    print(f"{len(META)} task x condition pages -> http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()