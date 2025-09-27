# hdc_ssl_viz_plus.py
# pip install torch torchhd scikit-learn umap-learn nltk

import os, re, math, random, hashlib, multiprocessing as mp
from typing import List, Tuple, Dict, Optional

# --- headless plotting (prevents Tk errors) ---
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchhd

from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.utils import shuffle as sk_shuffle

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

# =========================
# Config
# =========================
DATASET = "reuters"           # "reuters" or "20ng"
D = 10000
MAX_TOKENS: Optional[int] = 64
BATCH_SIZE = 256
SSL_EPOCHS = 50
LR_SSL = 1e-3
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reuters selection
REUTERS_TOPK = 10
REUTERS_MIN_LEN = 8

# 20NG selection (if used)
CATEGORIES_20NG = ['sci.space','rec.sport.hockey','comp.graphics','talk.politics.mideast']
MAX_TRAIN_PER_CLASS = 700
MAX_TEST_PER_CLASS  = 300

# HDC params
N_HASHES = 6
TRIG_SEED = 7
STEP_INTRA = 7
POS_STEP = 1
POS_BETA = 0.25
CHUNK_RULE_COEFF = 0.5
CHUNK_STEP = 11

# Head
CONV_GROUPS_PREFERRED = 64
CONV_KERNEL = 7
USE_COMPILE = False
USE_AMP = torch.cuda.is_available()

# Augs
DROP_P = 0.12
SPAN_MAX = 6

# Viz/metrics
RUN_SUPERVISED_UMAP = True
LINEAR_PROBE_EPOCHS = 25
SIL_SAMPLE_MAX = 2000        # subsample for silhouette (to avoid O(n^2))

# Speed
POOL_WORKERS  = max(1, (os.cpu_count() or 4) - 1)
MAP_CHUNKSIZE = 64

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True

# =========================
# Tokenization
# =========================
TOKEN_RE = re.compile(r"[A-Za-z']+")
def words_from_text(txt, max_tokens: Optional[int] = MAX_TOKENS) -> List[str]:
    if isinstance(txt, list): txt = " ".join(str(t) for t in txt)
    ws = TOKEN_RE.findall(str(txt).lower())
    return ws if max_tokens is None else ws[:max_tokens]

# =========================
# Stateless bipolar MAP
# =========================
class StatelessMAP:
    def __init__(self, D: int):
        self.D = int(D); self.cache: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _seed_from_key(key: str) -> int:
        h = hashlib.blake2b(key.encode(), digest_size=8).digest()
        return int.from_bytes(h,'little') & ((1<<63)-1)

    @torch.no_grad()
    def hv(self, key: str) -> torch.Tensor:
        if key in self.cache: return self.cache[key]
        g = torch.Generator(device=torch.device("cpu"))
        g.manual_seed(self._seed_from_key(key))
        bits = torch.randint(0,2,(self.D,),dtype=torch.int8,generator=g)
        vec = (bits.to(torch.float32)*2.0 - 1.0)   # ±1
        self.cache[key] = vec
        return vec

# =========================
# Trigram bundler
# =========================
def trigrams(word: str) -> List[str]:
    w = f"^{word.lower()}$"
    if len(w) < 3: return [w]
    return [w[i:i+3] for i in range(len(w)-2)]

class MultiHash3GramBundlerStateless:
    def __init__(self, hvgen: StatelessMAP, n_hashes=N_HASHES, seed=TRIG_SEED, device="cpu"):
        self.hvgen = hvgen; self.k = int(n_hashes); self.seed = int(seed)
        self.device = torch.device(device)
        self._tri: Dict[Tuple[str,int,int], torch.Tensor] = {}

    @property
    def D(self): return self.hvgen.D

    @torch.no_grad()
    def trigram_hv(self, g: str) -> torch.Tensor:
        key = (g,self.k,self.seed)
        if key in self._tri: return self._tri[key]
        acc = None
        for j in range(self.k):
            v = self.hvgen.hv(f"{g}|{j}|{self.seed}")
            acc = v.clone() if acc is None else acc + v
        hv = F.normalize(acc.to(self.device), dim=0)
        self._tri[key] = hv.cpu()
        return hv

# =========================
# Word/pos/sentence encoders
# =========================
class WordEncoderWithOrder:
    def __init__(self, tri: MultiHash3GramBundlerStateless, step_intra=STEP_INTRA):
        self.tri = tri; self.step = int(step_intra)
        self._cache: Dict[Tuple[str,int,int,int], torch.Tensor] = {}

    @property
    def D(self): return self.tri.D
    @property
    def device(self): return self.tri.device
    @property
    def k(self): return self.tri.k
    @property
    def seed(self): return self.tri.seed

    @torch.no_grad()
    def encode_word(self, w: str) -> torch.Tensor:
        key = (w,self.k,self.seed,self.step)
        if key in self._cache: return self._cache[key].to(self.device)
        gs = trigrams(w)
        if not gs:
            hv = torch.zeros(self.D, device=self.device)
        else:
            acc = self.tri.trigram_hv(gs[0]).to(self.device).clone()
            for g in gs[1:]:
                acc = torch.roll(acc, shifts=self.step, dims=0)
                acc = acc * self.tri.trigram_hv(g).to(self.device)
            hv = F.normalize(acc, dim=0)
        self._cache[key] = hv.cpu()
        return hv

class PositionalRotatorOne:
    def __init__(self, D: int, step=POS_STEP, device="cpu", seed=11, max_len=4096):
        self.D = int(D); self.step = int(step)
        dev = torch.device(device)
        g = torch.Generator(device=dev).manual_seed(seed ^ 0x9E3779B97F4A7C15)
        base = torchhd.random(1,D,vsa="MAP",generator=g,device=dev,requires_grad=False)[0]
        codes = [base]
        for i in range(1, max_len):
            codes.append(torch.roll(base, shifts=(i*self.step)%D, dims=0))
        self.codes = torch.stack(codes, dim=0)

    @torch.no_grad()
    def code(self, i: int, device=None) -> torch.Tensor:
        v = self.codes[i]; return v.to(device) if device is not None else v

class TokenAtPosition:
    def __init__(self, word_enc: WordEncoderWithOrder, pos_rot: PositionalRotatorOne, beta: float=POS_BETA):
        self.word_enc = word_enc; self.pos_rot = pos_rot; self.beta = float(beta)

    @property
    def device(self): return self.word_enc.device
    @property
    def D(self): return self.word_enc.D

    @torch.no_grad()
    def encode_many(self, words: List[str]) -> torch.Tensor:
        T = len(words)
        if T == 0: return torch.zeros(0, self.D, device=self.device)
        wv = torch.stack([self.word_enc.encode_word(w) for w in words], dim=0)
        if self.beta <= 0: return F.normalize(wv, dim=1)
        toks = []
        for i in range(T):
            pv = self.pos_rot.code(i, device=wv.device)
            toks.append(F.normalize(wv[i] + self.beta*(wv[i]*pv), dim=0))
        return torch.stack(toks, dim=0)

class ChunkRoleRotator:
    def __init__(self, D: int, step=CHUNK_STEP, device="cpu", seed=23, max_chunks=4096):
        self.D = int(D); self.step = int(step)
        dev = torch.device(device)
        g = torch.Generator(device=dev).manual_seed(seed ^ 0x5DEECE66D)
        base = torchhd.random(1,D,vsa="MAP",generator=g,device=dev,requires_grad=False)[0]
        roles = [base]
        for i in range(1, max_chunks):
            roles.append(torch.roll(base, shifts=(i*self.step)%D, dims=0))
        self.roles = torch.stack(roles, dim=0)

    @torch.no_grad()
    def code(self, c: int, device=None) -> torch.Tensor:
        v = self.roles[c]; return v.to(device) if device is not None else v

class SentenceEncoder:
    def __init__(self, tok_enc: TokenAtPosition, chunk_rot: ChunkRoleRotator, chunk_len: int):
        self.tok_enc = tok_enc; self.chunk_rot = chunk_rot; self.chunk_len = int(chunk_len)

    @property
    def device(self): return self.tok_enc.device
    @property
    def D(self): return self.tok_enc.D

    @torch.no_grad()
    def encode(self, words: List[str]) -> torch.Tensor:
        toks = self.tok_enc.encode_many(words)
        T = toks.size(0)
        if T == 0: return torch.zeros(self.D, device=self.device)
        agg = None; c = 0
        for i in range(0, T, self.chunk_len):
            chunk = toks[i:i+self.chunk_len].sum(dim=0)
            role = self.chunk_rot.code(c, device=chunk.device)
            chunk_emb = chunk * role
            agg = chunk_emb if agg is None else (agg + chunk_emb)
            c += 1
        return F.normalize(agg, dim=0)

# =========================
# Pool worker
# =========================
_worker_encoder = None
def _init_worker(D_, n_hashes, seed_trig, step_intra, pos_step, beta, chunk_len, max_pos_cache=4096):
    global _worker_encoder
    hv = StatelessMAP(D_)
    tri = MultiHash3GramBundlerStateless(hv, n_hashes=n_hashes, seed=seed_trig, device="cpu")
    word = WordEncoderWithOrder(tri, step_intra=step_intra)
    pos  = PositionalRotatorOne(D_, step=pos_step, device="cpu", seed=11, max_len=max_pos_cache)
    tok  = TokenAtPosition(word, pos, beta=beta)
    crot = ChunkRoleRotator(D_, step=CHUNK_STEP, device="cpu", seed=23, max_chunks=4096)
    _worker_encoder = SentenceEncoder(tok, crot, chunk_len=chunk_len)

def _encode_words(words: List[str]) -> torch.Tensor:
    return _worker_encoder.encode(words).cpu()

# =========================
# Conv head
# =========================
def best_group_divisor(D: int, preferred: int) -> int:
    for g in range(min(preferred, D), 0, -1):
        if D % g == 0: return g
    return 1

class SegmentConvHead(nn.Module):
    def __init__(self, D: int, groups_preferred=CONV_GROUPS_PREFERRED, kernel=CONV_KERNEL):
        super().__init__()
        assert kernel % 2 == 1
        self.D = D
        self.G = best_group_divisor(D, groups_preferred)
        self.L = D // self.G
        pad = kernel // 2
        self.dw = nn.Conv1d(self.G, self.G, kernel, padding=pad, groups=self.G, bias=True)
        self.pw = nn.Conv1d(self.G, self.G, 1, bias=True)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        y = x.view(B, self.G, self.L)
        y = F.gelu(self.dw(y))
        y = self.pw(y)
        return y.view(B, D)

def build_head(D: int) -> nn.Module:
    head = SegmentConvHead(D)
    if USE_COMPILE and hasattr(torch, "compile"):
        try: head = torch.compile(head)
        except Exception: pass
    return head.to(DEVICE)

# =========================
# Augmentations
# =========================
def aug_span_mask(words: List[str], max_span=SPAN_MAX) -> List[str]:
    L = len(words)
    if L < 6: return words
    span = min(max_span, max(3, L // 6))
    start = random.randint(0, L - span)
    return words[:start] + words[start + span:]

def aug_local_swap(words: List[str], window=2, n=1) -> List[str]:
    w = words[:]
    L = len(w)
    if L < 2: return w
    for _ in range(n):
        i = random.randrange(L)
        j = max(0, min(L-1, i + random.randint(-window, window)))
        w[i], w[j] = w[j], w[i]
    return w

def make_view(words: List[str]) -> List[str]:
    kept = [w for w in words if random.random() > DROP_P]
    if not kept: kept = words[:1]
    if random.random() < 0.5: kept = aug_span_mask(kept, SPAN_MAX)
    if random.random() < 0.3: kept = aug_local_swap(kept, 2, 1)
    return kept if MAX_TOKENS is None else kept[:MAX_TOKENS]

# =========================
# Data loaders
# =========================
def load_reuters(topk=REUTERS_TOPK, min_len=REUTERS_MIN_LEN):
    import nltk
    try:
        from nltk.corpus import reuters
    except Exception:
        nltk.download('reuters'); nltk.download('punkt')
        from nltk.corpus import reuters
    docs = []
    for fid in reuters.fileids():
        cats = reuters.categories(fid)
        if len(cats) != 1: continue
        txt = reuters.raw(fid)
        if len(TOKEN_RE.findall(txt)) < min_len: continue
        docs.append((txt, cats[0], 'train' if fid.startswith('training/') else 'test'))
    from collections import Counter
    cnt = Counter([c for _,c,_ in docs])
    keep = set([c for c,_ in cnt.most_common(topk)])
    Xtr, ytr, Xte, yte, classes = [], [], [], [], sorted(list(keep))
    cls2id = {c:i for i,c in enumerate(classes)}
    for txt, cat, sp in docs:
        if cat not in keep: continue
        if sp=='train': Xtr.append(txt); ytr.append(cls2id[cat])
        else:           Xte.append(txt); yte.append(cls2id[cat])
    return Xtr, ytr, Xte, yte, classes

def load_20ng():
    from sklearn.datasets import fetch_20newsgroups
    tr = fetch_20newsgroups(subset="train", categories=CATEGORIES_20NG, remove=("headers","footers","quotes"))
    te = fetch_20newsgroups(subset="test",  categories=CATEGORIES_20NG, remove=("headers","footers","quotes"))
    def cap(xs, ys, m):
        by: Dict[int,List[str]] = {}
        for x,y in zip(xs,ys): by.setdefault(int(y),[]).append(x)
        X, Y = [], []
        for c, arr in by.items():
            take = arr[:m]; X += take; Y += [c]*len(take)
        return X, Y
    Xtr, ytr = cap(tr.data, tr.target, MAX_TRAIN_PER_CLASS)
    Xte, yte = cap(te.data, te.target, MAX_TEST_PER_CLASS)
    classes = tr.target_names
    return Xtr, ytr, Xte, yte, classes

# =========================
# Helpers
# =========================
def batch_indices(n, bs):
    idx = list(range(n)); random.shuffle(idx)
    for i in range(0, n, bs): yield idx[i:i+bs]

def save_scatter(X2, labels, classes, fname: str, title: str):
    lab = np.asarray(labels)
    uniq = np.unique(lab)
    base = colormaps.get_cmap("tab20")
    colors = base.colors[:len(uniq)] if len(uniq) <= 20 else base.resampled(len(uniq))(np.linspace(0,1,len(uniq)))
    fig, ax = plt.subplots(figsize=(10,7.5))
    order = np.argsort([np.sum(lab==u) for u in uniq])[::-1]
    for rank, idx in enumerate(order):
        u = uniq[idx]
        m = (lab == u)
        ax.scatter(X2[m,0], X2[m,1], s=8, alpha=0.75, color=colors[idx],
                   label=str(classes[u] if u < len(classes) else u),
                   zorder=rank+1)
    if len(uniq) <= 15: ax.legend(loc='best', fontsize=8, ncol=2, frameon=False)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(fname, dpi=220); plt.close(fig)

def plot_confmat(cm: np.ndarray, classes, fname: str, title: str):
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    fig.tight_layout(); fig.savefig(fname, dpi=220); plt.close(fig)

# =========================
# Main
# =========================
def main():
    mp.freeze_support()
    print(f"Device: {DEVICE} | Pool workers: {POOL_WORKERS}")

    # data
    if DATASET.lower().startswith("reuters"):
        Xtr_raw, ytr, Xte_raw, yte, classes = load_reuters()
        prefix = "reuters"
    else:
        Xtr_raw, ytr, Xte_raw, yte, classes = load_20ng()
        prefix = "20ng"

    # tokenize
    Xtr = [words_from_text(t, MAX_TOKENS) for t in Xtr_raw]
    Xte = [words_from_text(t, MAX_TOKENS) for t in Xte_raw]
    ytr = np.asarray(ytr, dtype=np.int64); yte = np.asarray(yte, dtype=np.int64)

    # chunk length
    chunk_len = max(8, int(CHUNK_RULE_COEFF * math.sqrt(D)))

    # pool encoders
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=POOL_WORKERS, initializer=_init_worker,
                    initargs=(D, N_HASHES, TRIG_SEED, STEP_INTRA, POS_STEP, POS_BETA, chunk_len, 8192))

    # encode train clean
    H_clean = torch.stack(pool.map(_encode_words, Xtr, chunksize=MAP_CHUNKSIZE), dim=0)
    N = H_clean.size(0)
    print(f"H_clean: {tuple(H_clean.shape)}")

    # head + opt
    head = build_head(D)
    opt = torch.optim.AdamW(head.parameters(), lr=LR_SSL, weight_decay=3e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    # SSL training (Residual MCR)
    print("SSL training (segment conv head + residual MCR)...")
    for ep in range(1, SSL_EPOCHS+1):
        total = 0.0
        views1 = [make_view(ws) for ws in Xtr]
        views2 = [make_view(ws) for ws in Xtr]
        H1_all = torch.stack(pool.map(_encode_words, views1, chunksize=MAP_CHUNKSIZE), dim=0)
        H2_all = torch.stack(pool.map(_encode_words, views2, chunksize=MAP_CHUNKSIZE), dim=0)

        for bi in batch_indices(N, BATCH_SIZE):
            Hc = H_clean[bi].to(DEVICE, non_blocking=True)
            H1 = H1_all[bi].to(DEVICE, non_blocking=True)
            H2 = H2_all[bi].to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                Y1 = head(H1);  Y2 = head(H2)
                Hhat = F.normalize(H1 + Y1, dim=1)
                Hc_n = F.normalize(Hc, dim=1)
                loss = 1.0 - F.cosine_similarity(Hhat, Hc_n, dim=1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            total += float(loss.detach().item())
        print(f"Epoch {ep}/{SSL_EPOCHS} | SSL loss {total / max(1,(N+BATCH_SIZE-1)//BATCH_SIZE):.4f}")

    # features
    print("Encoding train/test features…")
    H_tr = H_clean.to(DEVICE)
    H_te = torch.stack(pool.map(_encode_words, Xte, chunksize=MAP_CHUNKSIZE), dim=0).to(DEVICE)
    with torch.no_grad():
        Ztr = F.normalize(H_tr + head(H_tr), dim=1).detach().cpu().numpy()
        Zte = F.normalize(H_te + head(H_te), dim=1).detach().cpu().numpy()

    # --------- Linear probe (GPU) ----------
    print("Training linear probe…")
    C = len(classes)
    probe = nn.Linear(D, C).to(DEVICE)
    ce = nn.CrossEntropyLoss()
    opt_p = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-3)

    # quick epochs
    Xtr_t = torch.from_numpy(Ztr).to(DEVICE); ytr_t = torch.from_numpy(ytr).long().to(DEVICE)
    Xte_t = torch.from_numpy(Zte).to(DEVICE); yte_t = torch.from_numpy(yte).long().to(DEVICE)

    ntr = Xtr_t.size(0)
    for ep in range(1, LINEAR_PROBE_EPOCHS+1):
        probe.train()
        order = torch.randperm(ntr, device=DEVICE)
        losses = []
        for i in range(0, ntr, BATCH_SIZE):
            idx = order[i:i+BATCH_SIZE]
            logits = probe(Xtr_t[idx])
            loss = ce(logits, ytr_t[idx])
            opt_p.zero_grad(set_to_none=True); loss.backward(); opt_p.step()
            losses.append(float(loss.item()))
        probe.eval()
        with torch.no_grad():
            acc = (probe(Xte_t).argmax(1) == yte_t).float().mean().item()
        if ep % max(1, LINEAR_PROBE_EPOCHS//5) == 0 or ep==1:
            print(f"Probe {ep}/{LINEAR_PROBE_EPOCHS} | loss {np.mean(losses):.3f} | test acc {acc:.3f}")

    # confusion matrix (image)
    probe.eval()
    with torch.no_grad():
        ypred = probe(Xte_t).argmax(1).cpu().numpy()
    cm = confusion_matrix(yte, ypred, labels=list(range(C)))
    plot_confmat(cm, classes, f"{prefix}_confmat.png", f"{prefix.upper()} Linear Probe — Confusion")

    # --------- PCA / UMAP ----------
    print("Saving PCA/UMAP images…")
    p = PCA(n_components=2, random_state=SEED).fit_transform(Zte)
    save_scatter(p, yte, classes, f"{prefix}_pca.png", f"{prefix.upper()} PCA")

    if HAS_UMAP:
        reducer = umap.UMAP(n_components=2, n_neighbors=35, min_dist=0.1,
                            metric="cosine", random_state=SEED)
        U = reducer.fit_transform(Zte)
        save_scatter(U, yte, classes, f"{prefix}_umap.png", f"{prefix.upper()} UMAP")

        if RUN_SUPERVISED_UMAP:
            reducer_sup = umap.UMAP(n_components=2, n_neighbors=35, min_dist=0.1,
                                    metric="cosine", target_metric="categorical",
                                    target_weight=0.3, random_state=SEED)
            U_sup = reducer_sup.fit_transform(Zte, y=yte)
            save_scatter(U_sup, yte, classes, f"{prefix}_umap_supervised.png",
                         f"{prefix.upper()} UMAP (supervised view)")

    # optional: silhouette (cosine) on a subsample to avoid O(n^2) blow-up
    try:
        from sklearn.metrics import silhouette_samples
        ns = min(SIL_SAMPLE_MAX, Zte.shape[0])
        if ns >= 50:
            idx = np.random.RandomState(SEED).choice(Zte.shape[0], size=ns, replace=False)
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder(); y_s = le.fit_transform(yte[idx])
            sil = silhouette_samples(Zte[idx], y_s, metric='cosine')
            # per-class mean
            means = []
            for k in range(len(le.classes_)):
                m = float(np.mean(sil[y_s==k])) if np.any(y_s==k) else 0.0
                means.append(m)
            # bar plot
            fig, ax = plt.subplots(figsize=(8,4))
            ax.bar(range(len(means)), means, color=colormaps.get_cmap("tab20").colors[:len(means)])
            ax.set_xticks(range(len(means))); ax.set_xticklabels([classes[i] for i in le.classes_], rotation=45, ha='right', fontsize=8)
            ax.set_ylabel("Silhouette (cosine)"); ax.set_title(f"{prefix.upper()} Silhouette by class (sample n={ns})")
            fig.tight_layout(); fig.savefig(f"{prefix}_silhouette.png", dpi=220); plt.close(fig)
    except Exception as e:
        print("Silhouette skipped:", e)

    pool.close(); pool.join()
    print("Done. Images saved:",
          f"{prefix}_pca.png, {prefix}_umap.png",
          f"{prefix}_umap_supervised.png" if RUN_SUPERVISED_UMAP and HAS_UMAP else "",
          f"{prefix}_confmat.png",
          f"{prefix}_silhouette.png")
if __name__ == "__main__":
    main()
