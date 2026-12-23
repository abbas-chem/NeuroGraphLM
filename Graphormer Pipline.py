import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score,  precision_score,  f1_score, matthews_corrcoef, confusion_matrix

from torch_geometric.data import Data
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import matthews_corrcoef

# ================================
# STEP 0 — REPRODUCIBILITY
# ================================
import random
import numpy as np
import torch
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Ensure deterministic behavior (may slow down training slightly)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(SEED)

# ================================
# CONFIG
# ================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SPD = 11
EMB_DIR = "esm_embeddings"

AA_TO_IDX = {
    "A":0,"C":1,"D":2,"E":3,"F":4,"G":5,"H":6,"I":7,"K":8,"L":9,
    "M":10,"N":11,"P":12,"Q":13,"R":14,"S":15,"T":16,"V":17,"W":18,"Y":19, "X":20   # unknown amino acid
}

IDX_TO_AA = {v: k for k, v in AA_TO_IDX.items()}  # ✅ useful for plots

TRAIN_EMB_FILE = os.path.join(EMB_DIR, "train_embeddings.pt")
TRAIN_LABELS_FILE = os.path.join(EMB_DIR, "train_labels.pt")
TEST_EMB_FILE = os.path.join(EMB_DIR, "test_embeddings.pt")
TEST_LABELS_FILE = os.path.join(EMB_DIR, "test_labels.pt")

os.makedirs(EMB_DIR, exist_ok=True)

# ================================
# RUN MODE
# ================================
RUN_TRAINING = True   # set True only when training is needed

# ================================
# STEP 1 — LOAD CSV
# ================================
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print("Train:", len(train_df), "Test:", len(test_df))

# ================================
# STEP 2 — ESM-2 EMBEDDINGS
# ================================
import esm

model_esm, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model_esm.eval().to(DEVICE)
batch_converter = alphabet.get_batch_converter()

@torch.no_grad()
def extract_esm(sequence):
    data = [("protein", sequence)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(DEVICE)
    rep = model_esm(tokens, repr_layers=[33])["representations"][33][0]
    return rep[1:-1].cpu()   # remove CLS/EOS

def embed_dataset(df, name):
    embs, labels = [], []
    print(f"Embedding {name}...")
    for seq, y in tqdm(zip(df.seq, df.label), total=len(df)):
        embs.append(extract_esm(seq))
        labels.append(int(y))
    return embs, labels

if not os.path.exists(TRAIN_EMB_FILE):
    train_embs, train_labels = embed_dataset(train_df, "TRAIN")
    test_embs, test_labels = embed_dataset(test_df, "TEST")

    torch.save(train_embs, TRAIN_EMB_FILE)
    torch.save(train_labels, TRAIN_LABELS_FILE)
    torch.save(test_embs, TEST_EMB_FILE)
    torch.save(test_labels, TEST_LABELS_FILE)
else:
    train_embs = torch.load(TRAIN_EMB_FILE)
    train_labels = torch.load(TRAIN_LABELS_FILE)
    test_embs = torch.load(TEST_EMB_FILE)
    test_labels = torch.load(TEST_LABELS_FILE)

print("Embeddings ready")

# ================================
# STEP 3 — GRAPH CONSTRUCTION
# ================================
def build_spatial_pos(L):
    mat = torch.zeros(L, L, dtype=torch.long)
    for i in range(L):
        for j in range(L):
            mat[i, j] = min(abs(i - j), MAX_SPD)
    return mat

def build_degree(L):
    deg = torch.ones(L, dtype=torch.long) * 2
    deg[0] = deg[-1] = 1
    return deg

def build_graph(emb, label, seq):
    L = emb.size(0)

    aa_idx = torch.tensor(
        [AA_TO_IDX.get(a, AA_TO_IDX["X"]) for a in seq],
        dtype=torch.long
    )
    return Data(
        x=emb.float(),
        spatial_pos=build_spatial_pos(L),
        in_degree=build_degree(L),
        y=torch.tensor(label, dtype=torch.long),
        aa=aa_idx               # ✅ ADD THIS
    )

train_graphs = [build_graph(e, y, s) for e, y, s in zip(train_embs, train_labels, train_df.seq)]
test_graphs  = [build_graph(e, y, s) for e, y, s in zip(test_embs, test_labels, test_df.seq)]


# ================================
# Split TRAIN → TRAIN / VAL (90% / 10%)
# ================================
from sklearn.model_selection import train_test_split

train_graphs, val_graphs = train_test_split(
    train_graphs,
    test_size=0.15,
    random_state=42,
    stratify=train_labels
)

print(f"Train graphs: {len(train_graphs)}")
print(f"Validation graphs: {len(val_graphs)}")

# ================================
# STEP A — CUSTOM COLLATE (CRITICAL)
# ================================
def graphormer_collate(batch):
    B = len(batch)
    max_len = max(d.x.size(0) for d in batch)
    dim = batch[0].x.size(1)

    x = torch.zeros(B, max_len, dim)
    spd = torch.full((B, max_len, max_len), MAX_SPD, dtype=torch.long)
    deg = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    y = torch.zeros(B, dtype=torch.long)

    for i, d in enumerate(batch):
        L = d.x.size(0)
        x[i, :L] = d.x
        spd[i, :L, :L] = d.spatial_pos
        deg[i, :L] = d.in_degree
        mask[i, :L] = True
        y[i] = d.y

    return {"x": x, "spatial_pos": spd, "in_degree": deg, "mask": mask, "y": y}

# ================================
# STEP 4 — GRAPHORMER ENCODER
# ================================
class GraphormerLayer(nn.Module):
    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        self.h = heads
        self.d = dim // heads

        self.qkv = nn.Linear(dim, dim * 3)
        self.o = nn.Linear(dim, dim)
        self.bias = nn.Embedding(MAX_SPD + 1, heads)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # ✅ DROPOUT
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),        # ✅ FFN dropout
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)         # ✅ FFN dropout
        )

    def forward(self, x, spd, mask=None, return_attn=False):
        """
        x:    [B, L, D]
        spd:  [B, L, L]
        mask: [B, L]  (True = real residue, False = padding)
        """
        B, L, D = x.shape

        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)

        q = q.view(B, L, self.h, self.d)
        k = k.view(B, L, self.h, self.d)
        v = v.view(B, L, self.h, self.d)

        # attention scores
        attn = torch.einsum("blhd,bmhd->bhlm", q, k) / (self.d ** 0.5)

        # spatial positional bias
        spd = spd.clamp(max=MAX_SPD)
        attn = attn + self.bias(spd).permute(0, 3, 1, 2)

        #  CRITICAL FIX: mask padded residues
        if mask is not None:
            # mask padded KEYS (columns)
            key_mask = (~mask).unsqueeze(1).unsqueeze(2)  # [B,1,1,L]
            attn = attn.masked_fill(key_mask, -1e9)

        # softmax
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)  # ✅

        # weighted sum
        out = torch.einsum("bhlm,bmhd->blhd", attn, v)
        out = out.reshape(B, L, D)

        x = x + self.resid_dropout(self.o(out))  # ✅
        x = x + self.ffn(self.norm2(x))

        if return_attn:
            return x, attn  # (B, H, L, L)
        return x



class GraphormerEncoder(nn.Module):
    def __init__(self, in_dim, dim=256, layers=2, heads=4, max_degree=256, dropout=0.0):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.deg_emb = nn.Embedding(max_degree, dim)      #nn.Embedding(num_embeddings, embedding_dim)  num_embeddings=maximum number of distinct degree values

        self.layers = nn.ModuleList([
            GraphormerLayer(dim, heads, dropout) for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, batch, return_attn=False):
        x = self.proj(batch["x"])
        x = x + self.deg_emb(batch["in_degree"])

        attn_maps = []

        for layer in self.layers:
            if return_attn:
                x, attn = layer(x, batch["spatial_pos"], mask=batch["mask"], return_attn=True)
                attn_maps.append(attn)
            else:
                x = layer(x, batch["spatial_pos"], mask=batch["mask"])

        x = self.norm(x)

        if return_attn:
            return x, attn_maps  # list of (B, H, L, L)
        return x


# ================================
# STEP 5 — CLASSIFIER
# ================================
class GraphormerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = GraphormerEncoder(1280)
        self.dropout = nn.Dropout(0.0)  # ✅
        self.head = nn.Linear(256, 2)

    def forward(self, batch, return_attn=False):
        if return_attn:
            x, attn_maps = self.encoder(batch, return_attn=True)
        else:
            x = self.encoder(batch)

        mask = batch["mask"].unsqueeze(-1)
        pooled = (x * mask).sum(1) / mask.sum(1)
        pooled = self.dropout(pooled)  # ✅
        logits = self.head(pooled)

        if return_attn:
            return logits, attn_maps
        return logits


# ================================
# STEP 6 — TRAINING AND Add VALIDATION DATALOADER
# ================================
train_loader = DataLoader(
    train_graphs,
    batch_size=8,
    shuffle=True,
    collate_fn=graphormer_collate,
    worker_init_fn=seed_worker,
    generator=g,
    num_workers=0   # or 0 if debugging
)


val_loader = DataLoader(
    val_graphs,
    batch_size=8,
    shuffle=False,
    collate_fn=graphormer_collate,
    worker_init_fn=seed_worker,
    generator=g,
    num_workers=0
)


test_loader = DataLoader(
    test_graphs,
    batch_size=8,
    shuffle=False,
    collate_fn=graphormer_collate,
    worker_init_fn=seed_worker,
    generator=g,
    num_workers=0
)


model = GraphormerClassifier().to(DEVICE)
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# ================================
# STEP 6A — METRIC TRACKING TRAIN / VALID / TEST FUNCTIONS
# ================================
# train_epoch(): updates weights, tracks training loss & MCC
# evaluate_loader(): validation MCC for model selection
# evaluate(): final test performance (called once)
train_losses = []
train_mccs  = []
val_losses = []
val_mccs  = []


def train_epoch():
    model.train()
    loss_sum, total = 0, 0
    all_preds, all_labels = [], []

    for batch in train_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        optimizer.zero_grad()

        logits = model(batch)
        loss = criterion(logits, batch["y"])
        loss.backward()
        optimizer.step()

        # FIX: weight loss by batch size  (cuz maybe all batches are not the same size, (especially last batch).)
        bs = batch["y"].size(0)
        loss_sum += loss.item() * bs
        total += bs

        preds = logits.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["y"].cpu().numpy())

    avg_loss = loss_sum / total
    train_mcc = matthews_corrcoef(all_labels, all_preds)

    return avg_loss, train_mcc

@torch.no_grad()
def evaluate():
    model.eval()
    probs, labels = [], []
    loss_sum, total = 0, 0

    for batch in test_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        logits = model(batch)
        loss = criterion(logits, batch["y"])

        loss_sum += loss.item()
        total += batch["y"].size(0)

        p = logits.softmax(1)[:, 1]
        probs.extend(p.cpu().numpy())
        labels.extend(batch["y"].cpu().numpy())

    avg_loss = loss_sum / total

    # Binary predictions
    preds = (np.array(probs) > 0.5).astype(int)
    labels = np.array(labels)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

    # Metrics
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)
    pre = precision_score(labels, preds, zero_division=0)
    f1  = f1_score(labels, preds, zero_division=0)
    mcc = matthews_corrcoef(labels, preds)

    sn = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # Sensitivity (Recall)
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0   # Specificity

    return avg_loss, acc, auc, pre, f1, mcc, sn, sp

# ✅ ADD THIS FUNCTION RIGHT HERE
@torch.no_grad()
def evaluate_loader(loader):
    model.eval()
    probs, labels = [], []

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        logits = model(batch)
        p = logits.softmax(1)[:, 1]
        probs.extend(p.cpu().numpy())
        labels.extend(batch["y"].cpu().numpy())

    preds = (np.array(probs) > 0.5).astype(int)
    labels = np.array(labels)

    mcc = matthews_corrcoef(labels, preds)
    return mcc

@torch.no_grad()
def evaluate_loss(loader):
    model.eval()
    loss_sum, total = 0, 0

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        logits = model(batch)
        loss = criterion(logits, batch["y"])

        bs = batch["y"].size(0)
        loss_sum += loss.item() * bs
        total += bs

    return loss_sum / total

# ================================
# STEP 6B — TRAINING LOOP
# ================================
if RUN_TRAINING:

    best_val_mcc = -1.0

    EPOCHS = 8

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_mcc = train_epoch()
        val_loss = evaluate_loss(val_loader)
        val_mcc = evaluate_loader(val_loader)

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        train_mccs.append(tr_mcc)
        val_mccs.append(val_mcc)

        # ✅ MODEL SELECTION BASED ON VALIDATION MCC
        if val_mcc > best_val_mcc:
            best_val_mcc = val_mcc
            torch.save(model.state_dict(), "best_model.pt")

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss {tr_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Train MCC {tr_mcc:.4f} | "
            f"Val MCC {val_mcc:.4f} (best={best_val_mcc:.4f})"
        )

# ================================
# FINAL TEST EVALUATION (ONCE)
# ================================

model.load_state_dict(torch.load("best_model.pt"))
model.eval()

(
    te_loss,
    te_acc,
    te_auc,
    te_pre,
    te_f1,
    te_mcc,
    te_sn,
    te_sp
) = evaluate()

print("\nFINAL TEST PERFORMANCE")
print(
    f"Test Loss {te_loss:.4f} | "
    f"Acc {te_acc:.4f} | AUC {te_auc:.4f} | "
    f"Pre {te_pre:.4f} | F1 {te_f1:.4f} | "
    f"MCC {te_mcc:.4f} | SN {te_sn:.4f} | SP {te_sp:.4f}"
)

# ================================
# FIGURE — TRAIN vs VALIDATION LOSS
# ================================

import os
os.makedirs("training_figures", exist_ok=True)

epochs = range(1, len(train_losses) + 1)

plt.figure(figsize=(6, 4))
plt.plot(epochs, train_losses, marker="o", label="Training Loss")
plt.plot(epochs, val_losses, marker="^", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_figures/train_val_loss_curve.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(epochs, train_mccs, marker="s", label="Training MCC")
plt.xlabel("Epoch")
plt.ylabel("MCC")
plt.title("Training MCC vs Epochs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_figures/train_mcc_curve.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(epochs, train_mccs, marker="s", label="Train MCC")
plt.plot(epochs, val_mccs, marker="^", label="Validation MCC")
plt.xlabel("Epoch")
plt.ylabel("MCC")
plt.title("Train vs Validation MCC")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_figures/train_val_mcc_curve.png", dpi=300)
plt.show()
plt.close()



# ================================
# STEP 7 — ATTENTION UTILITIES
# ================================

@torch.no_grad()
def collect_test_attention(model, loader):
    model.eval()
    all_attn = []

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        _, attn_maps = model(batch, return_attn=True)

        # attn_maps: list of [B, H, L, L]
        all_attn.append(attn_maps)

    return all_attn


def average_attention_by_distance(all_attn, max_dist=20, layer=0):
    """
    Returns attention averaged by residue distance
    """

    dist_bins = torch.zeros(max_dist + 1)
    counts = torch.zeros(max_dist + 1)

    for batch_attn in all_attn:
        attn = batch_attn[layer]      # [B, H, L, L]
        B, H, L, _ = attn.shape

        attn = attn.mean(1)           # [B, L, L] (avg heads)

        for b in range(B):
            a = attn[b]
            idx = torch.arange(L)
            dist = torch.abs(idx[:, None] - idx[None, :])

            for d in range(max_dist + 1):
                mask = dist == d
                if mask.any():
                    dist_bins[d] += a[mask].mean()
                    counts[d] += 1

    return dist_bins / counts.clamp(min=1)


@torch.no_grad()
def average_attention_matrix(all_attn, layer=0):
    """
    Returns averaged attention matrix [L, L]
    Handles variable-length sequences via per-sample averaging
    """

    mats = []

    for batch_attn in all_attn:
        attn = batch_attn[layer]     # [B, H, L, L]
        attn = attn.mean(1)          # average heads → [B, L, L]

        for i in range(attn.size(0)):
            mats.append(attn[i])

    # pad to max length
    max_len = max(m.size(0) for m in mats)
    padded = []

    for m in mats:
        pad = torch.zeros(max_len, max_len, device=m.device)
        pad[:m.size(0), :m.size(1)] = m
        padded.append(pad)

    stacked = torch.stack(padded)    # [N, Lmax, Lmax]
    return stacked.mean(0)           # [Lmax, Lmax]

# ================================
# # STEP 7A — GLOBAL ATTENTION ANALYSIS
# ================================

import matplotlib.pyplot as plt
import seaborn as sns

# 1) Collect attention across the FULL test set
all_attn = collect_test_attention(model, test_loader)

# 2) Average attention (choose layer)
# You can change layer=0 → layer=1, etc.
avg_dist_attn = average_attention_by_distance(
    all_attn,
    layer=0,
    max_dist=20   # you can change this
)  # shape: [max_dist + 1]

import matplotlib.pyplot as plt
import numpy as np
import os
os.makedirs("attention_figures", exist_ok=True)

distances = np.arange(len(avg_dist_attn))

plt.figure(figsize=(6, 4))
plt.plot(distances, avg_dist_attn.cpu().numpy(), marker="o")
plt.xlabel("Residue distance |i - j|")
plt.ylabel("Average attention weight")
plt.title("Distance-aware Graphormer Attention (Layer 0)")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "attention_figures/distance_attention_layer0.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Choose which layer you want biological interpretation from
STAT_LAYER = 1

avg_dist_attn = average_attention_by_distance(
    all_attn,
    layer=STAT_LAYER,
    max_dist=20
)

avg = avg_dist_attn.cpu().numpy()

short = avg[0:3].mean()      # distances 0–2
long  = avg[5:].mean()       # distances ≥5

print(f"[Layer {STAT_LAYER}] Short-range attention (|i-j| ≤ 2): {short:.4f}")
print(f"[Layer {STAT_LAYER}] Long-range attention (|i-j| ≥ 5): {long:.4f}")
# ================================
# FIGURE 3 — SHORT vs LONG RANGE ATTENTION
# ================================

plt.figure(figsize=(4, 4))
plt.bar(
    ["Short-range\n(|i-j| ≤ 2)", "Long-range\n(|i-j| ≥ 5)"],
    [short, long]
)
plt.ylabel("Average attention weight")
plt.title(f"Short vs Long-range Attention (Layer {STAT_LAYER})")
plt.tight_layout()

plt.savefig(
    "attention_figures/short_vs_long_attention_layer1.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()


num_layers = len(all_attn[0])

plt.figure(figsize=(7, 5))

for layer in range(num_layers):
    avg_dist_attn = average_attention_by_distance(
        all_attn, layer=layer, max_dist=20
    )
    plt.plot(
        avg_dist_attn.cpu().numpy(),
        label=f"Layer {layer}"
    )

plt.xlabel("Residue distance |i - j|")
plt.ylabel("Average attention")
plt.title("Distance-based Attention Across Layers")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "attention_figures/distance_attention_all_layers.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()


# ================================
# FIGURE 4 — AVERAGED ATTENTION HEATMAP
# ================================

avg_attn_mat = average_attention_matrix(all_attn, layer=0)
avg_attn_np = avg_attn_mat.cpu().numpy()

plt.figure(figsize=(6, 5))
sns.heatmap(
    avg_attn_np,
    cmap="viridis",
    square=True,
    cbar=True
)

plt.xlabel("Residue index")
plt.ylabel("Residue index")
plt.title("Averaged Graphormer Attention Heatmap (Layer 0)")
plt.tight_layout()

plt.savefig(
    "attention_figures/average_attention_heatmap_layer0.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# ================================
# FIGURE 4B — AVERAGED ATTENTION HEATMAP (LAYER 1)
# ================================

avg_attn_mat_l1 = average_attention_matrix(all_attn, layer=1)
avg_attn_np_l1 = avg_attn_mat_l1.cpu().numpy()

plt.figure(figsize=(6, 5))
sns.heatmap(
    avg_attn_np_l1,
    cmap="viridis",
    square=True,
    cbar=True
)

plt.xlabel("Residue index")
plt.ylabel("Residue index")
plt.title("Averaged Graphormer Attention Heatmap (Layer 1)")
plt.tight_layout()

plt.savefig(
    "attention_figures/average_attention_heatmap_layer1.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# ================================
# STEP 7B — ATTENTION-GUIDED RESIDUE & MOTIF ANALYSIS
# ================================

@torch.no_grad()
def collect_correct_neuropeptide_attention(model, loader):
    model.eval()

    all_attn = []
    all_masks = []

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        logits, attn_maps = model(batch, return_attn=True)

        probs = logits.softmax(1)[:, 1]
        preds = (probs > 0.5).long()

        labels = batch["y"]

        correct_neuro = (preds == labels) & (labels == 1)

        if correct_neuro.sum() == 0:
            continue

        # attn_maps = list of layers
        # stack -> [Layers, Batch, Heads, L, L]
        attn = torch.stack(attn_maps)

        all_attn.append(attn[:, correct_neuro])
        all_masks.append(batch["mask"][correct_neuro])

    return all_attn, all_masks


###############################################
# 2. Convert attention to residue importance
###############################################

def residue_attention_from_attn(attn_maps, masks):

    residue_attns = []

    for attn, mask in zip(attn_maps, masks):

        # Average over layers and heads
        attn = attn.mean(dim=(0,2))      # [B,L,L]

        # Total attention received
        res_attn = attn.sum(dim=1)        # [B,L]

        for i in range(res_attn.size(0)):

            L = int(mask[i].sum())

            vec = res_attn[i,:L]

            vec = vec / (vec.sum()+1e-8)

            residue_attns.append(vec.cpu())

    return residue_attns


#########################################################
# OPTION 1
# Relative-position attention profile
#########################################################

def plot_relative_attention(residue_attns, bins=100):

    profile = np.zeros(bins)
    counts = np.zeros(bins)

    for vec in residue_attns:

        vec = vec.numpy()

        L = len(vec)

        old_x = np.linspace(0,1,L)

        new_x = np.linspace(0,1,bins)

        interp = np.interp(new_x, old_x, vec)

        profile += interp

        counts += 1

    profile /= counts

    plt.figure(figsize=(7,4))

    plt.plot(np.linspace(0,100,bins), profile, linewidth=3)

    plt.xlabel("Relative sequence position (%)")

    plt.ylabel("Mean attention")

    plt.title("Attention Across Relative Peptide Position")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "attention_figures/relative_attention_profile.png",
        dpi=300
    )

    plt.show()

    plt.close()


#########################################################
# OPTION 2
# Compare N-terminal / Middle / C-terminal
#########################################################

def compare_terminal_attention(residue_attns):

    N_scores = []

    Mid_scores = []

    C_scores = []

    for vec in residue_attns:

        vec = vec.numpy()

        L = len(vec)

        n = max(1, int(0.20*L))

        c = max(1, int(0.20*L))

        m_start = n

        m_end = L-c

        N_scores.append(vec[:n].mean())

        Mid_scores.append(vec[m_start:m_end].mean())

        C_scores.append(vec[-c:].mean())

    means = [
        np.mean(N_scores),
        np.mean(Mid_scores),
        np.mean(C_scores)
    ]

    stds = [
        np.std(N_scores),
        np.std(Mid_scores),
        np.std(C_scores)
    ]

    plt.figure(figsize=(5,4))

    plt.bar(
        ["N-terminal","Middle","C-terminal"],
        means,
        yerr=stds,
        capsize=5,
        color=["green", "blue", "orange"]
    )
    

    plt.ylabel("Mean attention")

    plt.title("Attention Distribution Across Peptide Regions")

    plt.tight_layout()

    plt.savefig(
        "attention_figures/N_vs_C_attention.png",
        dpi=300
    )

    plt.show()

    plt.close()

    print("Average Attention")
    print("--------------------------")
    print(f"N-terminal : {means[0]:.4f}")
    print(f"Middle     : {means[1]:.4f}")
    print(f"C-terminal : {means[2]:.4f}")




#########################################################
# RUN EVERYTHING
#########################################################

all_attn_corr, all_masks_corr = collect_correct_neuropeptide_attention(
    model,
    test_loader
)

residue_attn = residue_attention_from_attn(
    all_attn_corr,
    all_masks_corr
)

# Option 1
plot_relative_attention(residue_attn)

# Option 2
compare_terminal_attention(residue_attn)



# ================================
# Motif discovery hook (FIXED for varlen)
# ================================

def extract_high_attention_segments_varlen(residue_attns, top_pct=0.1):
    """
    Works directly on variable-length attention vectors.
    """
    segments = []

    for r in residue_attns:
        L = len(r)
        k = max(1, int(top_pct * L))
        top_idx = torch.topk(r, k).indices.sort().values
        segments.append(top_idx.numpy())

    return segments


high_attention_segments = extract_high_attention_segments_varlen(
    residue_attn,
    top_pct=0.1
)

print("Example high-attention indices (first 5 peptides):")
for seg in high_attention_segments[:5]:
    print(seg)


# ================================
# N-terminal vs C-terminal Attention (20%)
# ================================

@torch.no_grad()
def terminal_attention_varlen(residue_attns, frac=0.2):
    n_vals, c_vals = [], []

    for r in residue_attns:
        L = len(r)
        k = max(1, int(frac * L))
        n_vals.append(r[:k].mean().item())
        c_vals.append(r[-k:].mean().item())

    return np.mean(n_vals), np.mean(c_vals)


# 🔑 FIX: actually compute values
n_term, c_term = terminal_attention_varlen(
    residue_attn,
    frac=0.2
)

print(f"N-terminal attention (10%): {n_term:.4f}")
print(f"C-terminal attention (10%): {c_term:.4f}")

# ---- FIGURE ----
plt.figure(figsize=(4, 4))
plt.bar(["N-terminal", "C-terminal"], [n_term, c_term], color=["green", "orange"])
plt.ylabel("Mean attention")
plt.title("Terminal-specific Attention Preference (Top 20%)")
plt.tight_layout()
plt.savefig("attention_figures/n_vs_c_terminal_attention.png", dpi=300)
plt.show()
plt.close()


# ================================
# Amino Acid Enrichment Analysis
# ================================

from collections import Counter

def aa_enrichment(high_segments, sequences):
    """
    high_segments: list of arrays of residue indices
    sequences: list of raw AA strings (e.g., test_df.seq.tolist())
    """
    high_aa = Counter()
    bg_aa = Counter()

    for seg, seq in zip(high_segments, sequences):

        # background distribution
        for aa in seq:
            if aa in AA_TO_IDX:
                bg_aa[aa] += 1

        # high-attention residues
        for idx in seg:
            idx = int(idx)               # safety
            if idx < len(seq):
                aa = seq[idx]
                if aa in AA_TO_IDX:
                    high_aa[aa] += 1

    total_high = sum(high_aa.values())
    total_bg = sum(bg_aa.values())

    enrich = {
        aa: (high_aa[aa] / max(1, total_high)) /
            (bg_aa[aa] / max(1, total_bg))
        for aa in AA_TO_IDX
        if bg_aa[aa] > 0
    }

    return enrich


test_sequences = test_df.seq.tolist()

print(type(test_df.seq.iloc[0]), test_df.seq.iloc[0][:10])
print(high_attention_segments[0][:5])

enrichment = aa_enrichment(
    high_attention_segments,
    test_df.seq.tolist()
)


# ---- FIGURE ----
aas, vals = zip(*sorted(enrichment.items(), key=lambda x: x[1], reverse=True))

plt.figure(figsize=(8, 4))
plt.bar(aas, vals)
plt.ylabel("Enrichment ratio")
plt.title("Amino Acid Enrichment in High-Attention Regions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("attention_figures/aa_enrichment_high_attention.png", dpi=300)
plt.show()
plt.close()


import random
import numpy as np

def permutation_test_enrichment(
    high_segments,
    sequences,
    aa,
    n_perm=1000,
    top_frac=0.2,
    seed=42
):
    """
    Tests whether AA enrichment is higher than random expectation.
    """
    random.seed(seed)
    np.random.seed(seed)

    # observed enrichment
    obs_enrich = aa_enrichment(high_segments, sequences)[aa]

    null_vals = []

    for _ in range(n_perm):
        perm_high = []

        for seq in sequences:
            L = len(seq)
            k = max(1, int(top_frac * L))
            perm_high.append(
                np.random.choice(L, size=k, replace=False)
            )

        perm_enrich = aa_enrichment(perm_high, sequences)
        null_vals.append(perm_enrich.get(aa, 0.0))

    null_vals = np.array(null_vals)
    p_value = (null_vals >= obs_enrich).mean()

    return obs_enrich, p_value, null_vals


# top 5 enriched AAs
top_aas = sorted(
    enrichment.items(),
    key=lambda x: x[1],
    reverse=True
)[:5]

print("\nPermutation test results:")
for aa, val in top_aas:
    obs, pval, _ = permutation_test_enrichment(
        high_attention_segments,
        test_df.seq.tolist(),
        aa,
        n_perm=1000
    )
    print(f"AA {aa}: enrichment={obs:.2f}, p={pval:.4f}")


# Attention: Neuropeptide vs Non-neuropeptide (CRITICAL COMPARISON)
@torch.no_grad()
def attention_by_class(model, loader, layer=0):
    neuro, non_neuro = [], []

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        labels = batch["y"]

        _, attn_maps = model(batch, return_attn=True)
        attn = attn_maps[layer].mean(1)

        for a, y in zip(attn, labels):
            val = a.mean().item()
            if y.item() == 1:
                neuro.append(val)
            else:
                non_neuro.append(val)

    return np.mean(neuro), np.mean(non_neuro)


neu_attn, non_attn = attention_by_class(
    model, test_loader, layer=STAT_LAYER
)

plt.figure(figsize=(4, 4))
plt.bar(["Neuropeptide", "Non-neuropeptide"], [neu_attn, non_attn])
plt.ylabel("Mean attention")
plt.title("Attention Distribution by Class")
plt.tight_layout()
plt.savefig("attention_figures/class_attention.png", dpi=300)
plt.show()
plt.close()

# ================================
# Attention-pooled embeddings
# ================================

@torch.no_grad()
def attention_pooled_embeddings(model, loader, layer=0):
    """
    Returns graph-level embeddings weighted by mean attention magnitude.
    Compatible with Graphormer outputs [B, D].
    """
    model.eval()

    all_embs = []
    all_labels = []

    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        graph_embs, attn_maps = model(batch, return_attn=True)
        # graph_embs: [B, D]
        # attn_maps[layer]: [B, H, L, L]

        attn = attn_maps[layer].mean(1)     # [B, L, L]
        attn_strength = attn.mean(dim=(1, 2))  # [B] scalar per graph

        # scale graph embeddings by attention magnitude
        pooled = graph_embs * attn_strength.unsqueeze(1)

        all_embs.append(pooled.cpu())
        all_labels.append(batch["y"].cpu())

    return (
        torch.cat(all_embs, dim=0).numpy(),
        torch.cat(all_labels, dim=0).numpy()
    )



X_attn, y_attn = attention_pooled_embeddings(
    model,
    test_loader,
    layer=0
)

# ================================
# t-SNE Visualization
# ================================

from sklearn.manifold import TSNE

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    max_iter=1000,
    random_state=42
)

X_tsne = tsne.fit_transform(X_attn)

plt.figure(figsize=(6, 5))
plt.scatter(
    X_tsne[y_attn == 0, 0],
    X_tsne[y_attn == 0, 1],
    s=25,
    alpha=0.6,
    label="Non-neuropeptide"
)
plt.scatter(
    X_tsne[y_attn == 1, 0],
    X_tsne[y_attn == 1, 1],
    s=25,
    alpha=0.6,
    label="Neuropeptide"
)

plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.title("t-SNE of Attention-pooled Graphormer Embeddings")
plt.legend()
plt.tight_layout()
plt.savefig("attention_figures/tsne_attention_pooled.png", dpi=300)
plt.show()
plt.close()

# ================================
# UMAP Visualization (Optional)
# ================================

import umap

reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    random_state=42
)

X_umap = reducer.fit_transform(X_attn)

plt.figure(figsize=(6, 5))
plt.scatter(
    X_umap[y_attn == 0, 0],
    X_umap[y_attn == 0, 1],
    s=25,
    alpha=0.6,
    label="Non-neuropeptide"
)
plt.scatter(
    X_umap[y_attn == 1, 0],
    X_umap[y_attn == 1, 1],
    s=25,
    alpha=0.6,
    label="Neuropeptide"
)

plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.title("UMAP of Attention-pooled Graphormer Embeddings")
plt.legend()
plt.tight_layout()
plt.savefig("attention_figures/umap_attention_pooled.png", dpi=300)
plt.show()
plt.close()


