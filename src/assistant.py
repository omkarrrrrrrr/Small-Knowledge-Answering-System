"""
Verdant Leaf Tea Co. — Knowledge Answering System (Groq Version)
"""

import os, re, sys, math, json, time
from pathlib import Path
from typing import Optional

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

from groq import Groq

BASE_DIR   = Path(__file__).parent.parent
FACTS_FILE = BASE_DIR / "knowledge" / "facts.md"
RULES_FILE = BASE_DIR / "knowledge" / "rules.toml"

# ── Load knowledge ────────────────────────────────────────────────────────────

def load_facts(path: Path) -> list[str]:
    chunks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("- "):
            chunks.append(line[2:].strip())
    return chunks

def load_rules(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    if tomllib is None:
        return _parse_rules_fallback(raw)
    data = tomllib.loads(raw)
    tone = data.get("config", {}).get("tone", "").strip()
    never_rules = []
    for rule in data.get("never_rules", []):
        never_rules.append({
            "id":          rule.get("id", ""),
            "description": rule.get("description", ""),
            "keywords":    [k.strip().lower() for k in rule.get("keywords", []) if k.strip()],
        })
    return {"tone": tone, "never_rules": never_rules}

def _parse_rules_fallback(raw: str) -> dict:
    tone = ""
    m = re.search(r'tone\s*=\s*"([^"]*)"', raw, re.DOTALL)
    if m: tone = m.group(1).strip()
    never_rules = []
    for block in re.finditer(r'\[\[never_rules\]\](.*?)(?=\[\[|\Z)', raw, re.DOTALL):
        text = block.group(1)
        def _get(key, t=text):
            m2 = re.search(rf'{key}\s*=\s*"([^"]*)"', t)
            return m2.group(1) if m2 else ""
        kw_match = re.search(r'keywords\s*=\s*\[(.*?)\]', text, re.DOTALL)
        keywords = []
        if kw_match:
            keywords = [k.strip().strip('"').lower() for k in kw_match.group(1).split(",") if k.strip().strip('"')]
        never_rules.append({"id": _get("id"), "description": _get("description"), "keywords": keywords})
    return {"tone": tone, "never_rules": never_rules}

# ── TF-IDF Retrieval ──────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

def _build_index(chunks: list[str]):
    N = len(chunks)
    df: dict[str, int] = {}
    tfs = []
    for chunk in chunks:
        tokens = _tokenize(chunk)
        freq: dict[str, int] = {}
        for t in tokens: freq[t] = freq.get(t, 0) + 1
        tfs.append({t: c / len(tokens) for t, c in freq.items()})
        for t in freq: df[t] = df.get(t, 0) + 1
    idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}
    return tfs, idf

def retrieve(query: str, chunks: list[str], tfs, idf, top_k: int = 4) -> list[str]:
    q_tokens = _tokenize(query)
    if not q_tokens: return []
    q_vec: dict[str, float] = {}
    for t in q_tokens: q_vec[t] = q_vec.get(t, 0) + 1
    q_vec = {t: (c / len(q_tokens)) * idf.get(t, 1) for t, c in q_vec.items()}
    scores = []
    for i, tf in enumerate(tfs):
        doc_vec = {t: v * idf.get(t, 1) for t, v in tf.items()}
        common = set(q_vec) & set(doc_vec)
        score = sum(q_vec[t] * doc_vec[t] for t in common)
        scores.append((score, i))
    scores.sort(reverse=True)
    return [chunks[i] for _, i in scores[:top_k] if _ > 0]

# ── Rules layer ───────────────────────────────────────────────────────────────

def check_rules_keywords(query: str, never_rules: list[dict]) -> Optional[dict]:
    q = query.lower()
    for rule in never_rules:
        for kw in rule["keywords"]:
            if kw in q: return rule
    return None

def check_rules_semantic(query: str, never_rules: list[dict], client: Groq) -> Optional[dict]:
    rules_summary = [{"id": r["id"], "description": r["description"]} for r in never_rules]
    prompt = f"""You are a compliance checker.
Respond ONLY with valid JSON — no markdown, no explanation:
{{"violated": true, "rule_id": "<id>"}} or {{"violated": false}}

Rules: {json.dumps(rules_summary)}
Question: {query}"""
    
    resp = None
    for m in ["llama-3.3-70b-versatile", "llama3-8b-8192", "mixtral-8x7b-32768"]:
        try:
            resp = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            break
        except Exception:
            continue
            
    if not resp: return None
    raw = resp.choices[0].message.content.strip()
    try:
        result = json.loads(raw)
        if result.get("violated"):
            rule_id = result.get("rule_id", "")
            return next((r for r in never_rules if r["id"] == rule_id), None)
    except json.JSONDecodeError:
        pass
    return None

def check_rules(query: str, never_rules: list[dict], client: Groq) -> Optional[str]:
    rule = check_rules_keywords(query, never_rules)
    if rule: return rule["description"]
    rule = check_rules_semantic(query, never_rules, client)
    if rule: return rule["description"]
    return None

def generate_answer(query: str, retrieved: list[str], tone: str, client: Groq) -> str:
    facts_block = "\n".join(f"• {f}" for f in retrieved) if retrieved else "(no relevant facts retrieved)"
    prompt = f"""You are the Verdant Leaf Tea Co. assistant.
TONE: {tone}
KNOWLEDGE BASE (use ONLY these facts):
{facts_block}
RULES: Answer ONLY from the knowledge base. If you cannot, say "I don't have that information in my knowledge base." Never invent facts. Keep to 2-4 sentences.
Question: {query}"""
    
    resp = None
    for m in ["llama-3.3-70b-versatile", "llama3-8b-8192", "mixtral-8x7b-32768"]:
        try:
            resp = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            break
        except Exception:
            continue
            
    if not resp: return "I am temporarily unavailable. Please try again in a moment."
    return resp.choices[0].message.content.strip()

# ── Callable Interface (Task C) ───────────────────────────────────────────────

class VerdantLeafAssistant:
    def __init__(self, knowledge_dir: Optional[Path] = None):
        self.knowledge_dir = knowledge_dir or BASE_DIR / "knowledge"
        self._load()

    def _load(self):
        self.facts  = load_facts(self.knowledge_dir / "facts.md")
        self.config = load_rules(self.knowledge_dir / "rules.toml")
        self.tfs, self.idf = _build_index(self.facts)
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("ERROR: GROQ_API_KEY not set.")
            sys.exit(1)
        self.client = Groq(api_key=api_key)

    def ask(self, query: str) -> dict:
        never_rules = self.config["never_rules"]
        tone        = self.config["tone"]
        decline_msg = check_rules(query, never_rules, self.client)
        if decline_msg:
            return {"query": query, "answer": decline_msg, "declined": True, "retrieved": []}
        retrieved = retrieve(query, self.facts, self.tfs, self.idf)
        answer    = generate_answer(query, retrieved, tone, self.client)
        return {"query": query, "answer": answer, "declined": False, "retrieved": retrieved}

# ── Web UI server ─────────────────────────────────────────────────────────────

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Verdant Leaf Tea Co.</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=Inter:wght@300;400;500&display=swap');
  *{margin:0;padding:0;box-sizing:border-box}
  :root{--green:#2d6a4f;--light:#d8f3dc;--dark:#1b4332;--accent:#52b788;--warn:#e76f51;--bg:#f8fdf9;--card:#fff}
  body{font-family:'Inter',sans-serif;background:var(--bg);min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:40px 20px}
  header{text-align:center;margin-bottom:48px}
  .leaf{font-size:3rem;margin-bottom:8px}
  h1{font-family:'Playfair Display',serif;font-size:2.4rem;color:var(--dark);letter-spacing:-0.5px}
  .tagline{color:#6b8f71;font-weight:300;margin-top:6px;font-size:0.95rem;letter-spacing:0.5px}
  .search-wrap{width:100%;max-width:680px;position:relative;margin-bottom:32px}
  .search-box{width:100%;padding:18px 60px 18px 24px;border:2px solid #c8e6c9;border-radius:50px;font-size:1rem;font-family:'Inter',sans-serif;background:var(--card);outline:none;color:#1b4332;transition:border-color .2s,box-shadow .2s;box-shadow:0 2px 12px rgba(45,106,79,.07)}
  .search-box:focus{border-color:var(--accent);box-shadow:0 4px 20px rgba(82,183,136,.15)}
  .search-box::placeholder{color:#a5c4a8}
  .search-btn{position:absolute;right:8px;top:50%;transform:translateY(-50%);background:var(--green);border:none;border-radius:50px;width:44px;height:44px;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:background .2s}
  .search-btn:hover{background:var(--dark)}
  .search-btn svg{width:18px;height:18px;fill:white}
  .suggestions{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:40px;justify-content:center;max-width:680px}
  .chip{background:var(--card);border:1.5px solid #c8e6c9;color:var(--dark);padding:7px 16px;border-radius:50px;font-size:0.82rem;cursor:pointer;transition:all .15s;font-family:'Inter',sans-serif}
  .chip:hover{background:var(--light);border-color:var(--accent)}
  .result-card{width:100%;max-width:680px;background:var(--card);border-radius:20px;padding:28px 32px;box-shadow:0 4px 24px rgba(45,106,79,.09);display:none;animation:slideUp .3s ease}
  @keyframes slideUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
  .result-card.declined{border-left:4px solid var(--warn)}
  .result-card.answered{border-left:4px solid var(--accent)}
  .result-label{font-size:0.72rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:12px}
  .answered .result-label{color:var(--accent)}
  .declined .result-label{color:var(--warn)}
  .result-text{color:#1b4332;line-height:1.75;font-size:1rem}
  .facts-section{margin-top:20px;padding-top:20px;border-top:1px solid #e8f5e9}
  .facts-label{font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#6b8f71;margin-bottom:10px}
  .fact-item{font-size:0.83rem;color:#4a7c59;padding:5px 0;padding-left:14px;position:relative;line-height:1.5}
  .fact-item::before{content:"▸";position:absolute;left:0;color:var(--accent)}
  .spinner{display:none;text-align:center;padding:24px;color:var(--accent)}
  .spinner svg{animation:spin 1s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  footer{margin-top:auto;padding-top:48px;color:#a5c4a8;font-size:0.78rem;text-align:center}
</style>
</head>
<body>
<header>
  <div class="leaf">🍃</div>
  <h1>Verdant Leaf Tea Co.</h1>
  <p class="tagline">Ask us anything about our teas, brewing, or the company</p>
</header>

<div class="search-wrap">
  <input class="search-box" id="q" type="text" placeholder="e.g. Which tea is best for mornings?" autocomplete="off">
  <button class="search-btn" onclick="ask()">
    <svg viewBox="0 0 24 24"><path d="M21 21l-4.35-4.35M17 11A6 6 0 1 1 5 11a6 6 0 0 1 12 0z" stroke="white" stroke-width="2.5" fill="none" stroke-linecap="round"/></svg>
  </button>
</div>

<div class="suggestions">
  <span class="chip" onclick="setQ(this)">What teas do you offer?</span>
  <span class="chip" onclick="setQ(this)">How do I brew green tea?</span>
  <span class="chip" onclick="setQ(this)">Which tea has no caffeine?</span>
  <span class="chip" onclick="setQ(this)">Tell me about Morning Mist</span>
  <span class="chip" onclick="setQ(this)">Can tea cure anxiety?</span>
  <span class="chip" onclick="setQ(this)">Where are you based?</span>
</div>

<div class="spinner" id="spinner">
  <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>
  <p style="margin-top:8px;font-size:.85rem">Brewing your answer...</p>
</div>

<div class="result-card" id="result">
  <div class="result-label" id="result-label"></div>
  <div class="result-text" id="result-text"></div>
  <div class="facts-section" id="facts-section" style="display:none">
    <div class="facts-label">Facts used</div>
    <div id="facts-list"></div>
  </div>
</div>

<footer>Verdant Leaf Tea Co. · Darjeeling, India · Est. 2011</footer>

<script>
  document.getElementById('q').addEventListener('keydown', e => { if(e.key==='Enter') ask(); });
  function setQ(el){ document.getElementById('q').value = el.textContent.trim(); ask(); }
  async function ask(){
    const q = document.getElementById('q').value.trim();
    if(!q) return;
    document.getElementById('result').style.display='none';
    document.getElementById('spinner').style.display='block';
    try{
      const res = await fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({query:q})});
      const data = await res.json();
      document.getElementById('spinner').style.display='none';
      const card = document.getElementById('result');
      card.className = 'result-card ' + (data.declined ? 'declined' : 'answered');
      document.getElementById('result-label').textContent = data.declined ? '🚫 Outside my knowledge' : '🍃 Verdant Leaf';
      document.getElementById('result-text').textContent = data.answer;
      const fs = document.getElementById('facts-section');
      if(data.retrieved && data.retrieved.length > 0 && !data.declined){
        fs.style.display='block';
        document.getElementById('facts-list').innerHTML = data.retrieved.map(f=>`<div class="fact-item">${f}</div>`).join('');
      } else { fs.style.display='none'; }
      card.style.display='block';
    } catch(e){
      document.getElementById('spinner').style.display='none';
      alert('Something went wrong. Check the terminal.');
    }
  }
</script>
</body>
</html>"""

def run_web(bot, port=5000):
    import http.server, urllib.parse
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        def do_POST(self):
            if self.path == "/ask":
                length = int(self.headers["Content-Length"])
                body   = json.loads(self.rfile.read(length))
                result = bot.ask(body.get("query",""))
                resp   = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
    server = http.server.HTTPServer(("", port), Handler)
    print(f"\n  🍃  Verdant Leaf Tea Co. is running!")
    print(f"  Open this in your browser → http://localhost:{port}\n")
    print(f"  Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Goodbye! 🍵")

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    bot = VerdantLeafAssistant()
    if "--cli" in sys.argv:
        from rich.console import Console
        from rich.panel import Panel
        c = Console()
        c.print(Panel("[bold green]🍃 Verdant Leaf Tea Co.[/bold green]\nType your question or 'quit'.", border_style="green"))
        while True:
            try: q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt): break
            if not q: continue
            if q.lower() in {"quit","exit"}: break
            r = bot.ask(q)
            style = "red" if r["declined"] else "green"
            c.print(Panel(r["answer"], border_style=style))
    else:
        run_web(bot)

if __name__ == "__main__":
    main()