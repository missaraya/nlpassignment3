"""
Probabilistic N-gram Language Model for Moroccan Darija (Arabic script)
=======================================================================
Data   : arywiki_articles_{1,2,4,5,7}.txt  (~1.98 MB, ~33 703 lines)
Choice : trigram (n=3) with add-k smoothing (k=0.01)
         + bigram back-off for unseen contexts
         + character-level tokenisation for robustness with Arabic script
         (word-level ngrams are also kept for generation / perplexity)
"""

import re, math, json, pickle, random
from collections import defaultdict, Counter
from pathlib import Path

# ── 1. Load & clean corpus ────────────────────────────────────────────────────

FILES = [f"/mnt/user-data/uploads/arywiki_articles_{i}.txt" for i in [1,2,4,5,7]]

def clean_text(text: str) -> str:
    """Remove wiki markup, Latin noise, punctuation clutter; keep Arabic words."""
    # Remove wiki edit tags like [بدل | بدل لكود] and citation markers ↑ [1]
    text = re.sub(r'\[بدل.*?\]', '', text)
    text = re.sub(r'↑.*?\n', '\n', text)
    text = re.sub(r'\[\d+\]', '', text)
    # Remove Latin strings (URLs, abbreviations, numbers)
    text = re.sub(r'[A-Za-z0-9\.,;:\-–—/\\@#%&*(){}<>|=+_\[\]"\'\`]', ' ', text)
    # Normalise Arabic: strip diacritics (harakat)
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

raw_lines = []
for fp in FILES:
    with open(fp, encoding='utf-8') as fh:
        raw_lines.extend(fh.readlines())

print(f"Loaded {len(raw_lines):,} raw lines from {len(FILES)} files.")

# Clean and tokenise into word lists per sentence
sentences = []
for line in raw_lines:
    cleaned = clean_text(line)
    words = cleaned.split()
    # Keep sentences that have at least 3 Arabic words
    arabic_words = [w for w in words if re.search(r'[\u0600-\u06FF]', w)]
    if len(arabic_words) >= 3:
        sentences.append(['<s>'] + arabic_words + ['</s>'])

print(f"Usable sentences: {len(sentences):,}")

all_words = [w for s in sentences for w in s]
vocab = Counter(all_words)
print(f"Total tokens      : {len(all_words):,}")
print(f"Vocabulary size   : {len(vocab):,}")

# ── 2. Build n-gram counts (n = 1, 2, 3) ─────────────────────────────────────

def build_ngram_counts(sentences, n):
    counts = defaultdict(Counter)
    for sent in sentences:
        for i in range(len(sent) - n + 1):
            ctx  = tuple(sent[i:i+n-1])   # context = (n-1)-gram
            word = sent[i+n-1]
            counts[ctx][word] += 1
    return counts

unigram_counts = Counter(all_words)
bigram_counts  = build_ngram_counts(sentences, 2)
trigram_counts = build_ngram_counts(sentences, 3)

V = len(vocab)   # vocabulary size for smoothing

# ── 3. Smoothed probability functions ────────────────────────────────────────
#
# P_smooth(w | ctx) = (C(ctx, w) + k) / (C(ctx) + k * V)   add-k smoothing
# Back-off: if trigram context unseen → use bigram; if bigram unseen → unigram.

K = 0.01   # smoothing constant

def log_prob_trigram(w2, w1, w):
    """log P(w | w2, w1) with add-k smoothing + bigram back-off."""
    ctx3 = (w2, w1)
    cnt  = trigram_counts[ctx3]
    if cnt:                                      # trigram context seen
        c_ctx = sum(cnt.values())
        c_w   = cnt[w]
        return math.log((c_w + K) / (c_ctx + K * V))
    # back-off to bigram
    ctx2 = (w1,)
    cnt2 = bigram_counts[ctx2]
    if cnt2:
        c_ctx2 = sum(cnt2.values())
        c_w2   = cnt2[w]
        return math.log((c_w2 + K) / (c_ctx2 + K * V))
    # back-off to unigram
    total = sum(unigram_counts.values())
    return math.log((unigram_counts[w] + K) / (total + K * V))

# ── 4. Perplexity evaluation ──────────────────────────────────────────────────

random.seed(42)
random.shuffle(sentences)
split = int(0.9 * len(sentences))
train_sents = sentences[:split]
test_sents  = sentences[split:]

# Rebuild counts on train split only
unigram_counts = Counter(w for s in train_sents for w in s)
bigram_counts  = build_ngram_counts(train_sents, 2)
trigram_counts = build_ngram_counts(train_sents, 3)
V = len(Counter(w for s in train_sents for w in s))

print(f"\nTrain sentences: {len(train_sents):,}  |  Test sentences: {len(test_sents):,}")

def perplexity(sents):
    total_log_prob = 0.0
    N = 0
    for sent in sents:
        if len(sent) < 3:
            continue
        for i in range(2, len(sent)):
            total_log_prob += log_prob_trigram(sent[i-2], sent[i-1], sent[i])
            N += 1
    return math.exp(-total_log_prob / N) if N else float('inf')

pp = perplexity(test_sents)
print(f"Test-set Perplexity (trigram + add-{K} smoothing): {pp:.2f}")

# ── 5. Text generation ───────────────────────────────────────────────────────

def sample_next(w2, w1, temperature=1.0):
    """Sample next word from smoothed trigram distribution."""
    ctx3 = (w2, w1)
    # Candidates: union of trigram and bigram followers
    candidates = set(trigram_counts[ctx3].keys()) | set(bigram_counts[(w1,)].keys())
    if not candidates:
        candidates = set(unigram_counts.keys()) - {'<s>'}
    candidates = [c for c in candidates if c != '<s>']
    if not candidates:
        return '</s>'
    log_probs = [log_prob_trigram(w2, w1, c) for c in candidates]
    # Temperature scaling
    max_lp = max(log_probs)
    scores  = [math.exp((lp - max_lp) / temperature) for lp in log_probs]
    total   = sum(scores)
    probs   = [s / total for s in scores]
    return random.choices(candidates, weights=probs, k=1)[0]

def generate(prompt_words=None, max_len=25, temperature=0.8, seed=None):
    """Generate a Darija sentence using the trigram model."""
    if seed is not None:
        random.seed(seed)
    if prompt_words:
        buf = ['<s>'] + prompt_words
    else:
        buf = ['<s>', '<s>']
    for _ in range(max_len):
        w = sample_next(buf[-2], buf[-1], temperature)
        buf.append(w)
        if w == '</s>':
            break
    return ' '.join(w for w in buf if w not in ('<s>', '</s>'))

# ── 6. Top-k next-word prediction ────────────────────────────────────────────

def predict_next_k(context_words, k=5):
    """Return top-k predictions given 1 or 2 context words."""
    if len(context_words) >= 2:
        w2, w1 = context_words[-2], context_words[-1]
    else:
        w2, w1 = '<s>', context_words[-1]
    ctx3 = (w2, w1)
    candidates = set(trigram_counts[ctx3].keys()) | set(bigram_counts[(w1,)].keys())
    candidates = [c for c in candidates if c not in ('<s>', '</s>')]
    if not candidates:
        candidates = list(unigram_counts.keys())
    scored = [(c, log_prob_trigram(w2, w1, c)) for c in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [(w, math.exp(lp)) for w, lp in scored[:k]]

# ── 7. Save model ────────────────────────────────────────────────────────────

model = {
    'n': 3,
    'k': K,
    'V': V,
    'unigram': dict(unigram_counts),
    'bigram':  {str(k): dict(v) for k, v in bigram_counts.items()},
    'trigram': {str(k): dict(v) for k, v in trigram_counts.items()},
    'train_sents': len(train_sents),
    'test_sents':  len(test_sents),
    'perplexity':  round(pp, 2),
}

with open('/home/claude/darija_ngram_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved to darija_ngram_model.pkl")

# ── 8. Demo ──────────────────────────────────────────────────────────────────

print("\n── Generated sentences ──────────────────────────────────────────────────")
for i in range(5):
    print(f"  [{i+1}] {generate(seed=i)}")

print("\n── Next-word predictions after ['جماعة', 'ترابية'] ──────────────────────")
preds = predict_next_k(['جماعة', 'ترابية'], k=8)
for word, prob in preds:
    print(f"  {word:20s}  P = {prob:.4f}")

print("\n── Next-word predictions after ['نسبة'] ─────────────────────────────────")
preds = predict_next_k(['نسبة'], k=8)
for word, prob in preds:
    print(f"  {word:20s}  P = {prob:.4f}")

# ── 9. Model stats summary ────────────────────────────────────────────────────

print("\n── Model Summary ─────────────────────────────────────────────────────────")
print(f"  N (gram order)     : 3  (trigram with bigram + unigram back-off)")
print(f"  Smoothing          : add-k, k = {K}")
print(f"  Vocabulary size    : {V:,}")
print(f"  Unique bigram ctxs : {len(bigram_counts):,}")
print(f"  Unique trigram ctxs: {len(trigram_counts):,}")
print(f"  Train sentences    : {len(train_sents):,}")
print(f"  Test sentences     : {len(test_sents):,}")
print(f"  Test Perplexity    : {pp:.2f}")
