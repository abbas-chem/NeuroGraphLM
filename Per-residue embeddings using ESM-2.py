import torch
import pandas as pd
from tqdm import tqdm
import esm
import os

# ======================================================
# STEP 1 — Load CSVs
# ======================================================

train_path = "train.csv"
test_path = "testsetNeuroCL.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Train size:", len(train_df))
print("Test size:", len(test_df))

# ======================================================
# STEP 2 — Load ESM-2 Model (residue embeddings)  Extract per-residue embeddings using ESM-2 (esm2_t33_650M_UR50D) from Meta’s esm library
# ======================================================

print("Loading ESM-2 model...")
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()
batch_converter = alphabet.get_batch_converter()

# You can use GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# ======================================================
# Function to extract per-residue embeddings
# ======================================================

@torch.no_grad()
def extract_esm2_embeddings(sequence):
    """
    Returns:
      - residue embeddings: Tensor [L, 1280]
    """
    data = [("protein", sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)

    batch_tokens = batch_tokens.to(device)
    results = model(batch_tokens, repr_layers=[33], return_contacts=False)

    token_reps = results["representations"][33][0]  # shape [L+2, 1280]
    residue_embeds = token_reps[1:-1]               # remove <CLS> and <EOS>
    return residue_embeds.cpu()


# ======================================================
# STEP 2 — Run embedding extraction for datasets
# ======================================================

def embed_dataset(df, name):
    embeddings = []
    labels = []

    print(f"\nExtracting embeddings for {name} set...")

    for seq, label in tqdm(zip(df["seq"], df["label"]), total=len(df)):
        emb = extract_esm2_embeddings(seq)
        embeddings.append(emb)  # variable-length tensor [L, 1280]
        labels.append(label)

    return embeddings, labels


train_embeddings, train_labels = embed_dataset(train_df, "TRAIN")
test_embeddings, test_labels = embed_dataset(test_df, "TEST")

# ======================================================
# SAVE TO FILES
# ======================================================

os.makedirs("esm_embeddings", exist_ok=True)

torch.save(train_embeddings, "esm_embeddings/train_embeddings.pt")
torch.save(test_embeddings, "esm_embeddings/testsetNeuroCL_embeddings.pt")
torch.save(train_labels, "esm_embeddings/train_labels.pt")
torch.save(test_labels, "esm_embeddings/testsetNeuroCL_labels.pt")

print("\nSaved embedding tensors to esm_embeddings/ folder ")
print("Example embedding shape:", train_embeddings[0].shape)  # e.g. torch.Size([25, 1280]) Each tensor shape: [L, 1280], where L = peptide length, ESM-2 produces a 1280-dimensional feature vector for every residue


