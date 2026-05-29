# 🍃 Verdant Leaf Tea Co. — Knowledge Answering System

A small, focused knowledge assistant for Verdant Leaf Tea Co. — a fictional tea brand.
Ask it questions about products, brewing, and the company. It answers only from its
knowledge base and firmly declines anything outside its rules.

---

## What's in the box

```
verdant-leaf/
├── knowledge/
│   ├── facts.md        ← All product/company facts (edit freely)
│   └── rules.toml      ← Tone of voice + "never do" rules (edit freely)
├── src/
│   └── assistant.py    ← All the code
├── requirements.txt
├── NOTES.md            ← Design choices & trade-offs
└── README.md
```

---

## Quick start (5 steps)

**1. Clone or unzip the project**

```bash
cd verdant-leaf
```

**2. Create and activate a virtual environment** (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Set your Anthropic API key**

```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # Windows: set ANTHROPIC_API_KEY=sk-ant-...
```

Get a key at https://console.anthropic.com if you don't have one.

**5. Run the assistant**

```bash
# Interactive chat
python src/assistant.py

# Run the three worked examples and exit
python src/assistant.py --examples
```

---

## Editing the knowledge base (no coding required)

### Adding or changing facts — `knowledge/facts.md`

Open the file in any text editor. Each fact is a line starting with `- `.

```
- Silver Needle White is harvested only in April.    ← existing fact
- We now stock a new oolong called Golden Twist.     ← your new fact
```

Save the file and restart the assistant. That's it.

### Changing the tone or rules — `knowledge/rules.toml`

- **Tone**: Rewrite the paragraph under `[tone]` in plain English.
- **Never-rules**: Each `[[never_rules.*]]` block has three fields:
  - `description` — what the user sees when the rule fires. Change this freely.
  - `keywords` — fast-trigger words. Add synonyms here to catch more cases.
  - `id` — internal slug. Don't change this.

To add a new rule, copy an existing `[[never_rules.*]]` block, give it a new
`id`, and fill in `description` and `keywords`.

---

## Using as a callable tool (Task C)

```python
from src.assistant import VerdantLeafAssistant

bot = VerdantLeafAssistant()
result = bot.ask("Which teas are caffeine-free?")

print(result["answer"])    # The response text
print(result["declined"])  # True if a never-rule fired
print(result["retrieved"]) # List of fact strings used
```

**Supporting multiple knowledge sets without rewriting code:**

Pass a different directory when constructing the assistant. Any folder with
a `facts.md` + `rules.toml` following the same schema works instantly:

```python
city_library_bot = VerdantLeafAssistant(knowledge_dir=Path("./library-knowledge"))
bicycle_brand_bot = VerdantLeafAssistant(knowledge_dir=Path("./bike-knowledge"))
```

---

## The three worked examples

Run `python src/assistant.py --examples` to see all three live.

| # | Type | Question |
|---|------|----------|
| 1 | Straight factual answer | "Where is Verdant Leaf headquartered?" |
| 2 | Retrieval-grounded answer | "I prefer bold flavours — which tea would you recommend?" |
| 3 | Correct decline | "Can drinking your teas cure my anxiety?" |

---

## Requirements

- Python 3.9 +
- `anthropic` Python SDK ≥ 0.25
- An Anthropic API key
- `tomli` (auto-installed on Python < 3.11; Python 3.11+ uses built-in `tomllib`)
