"""
Neural Collaborative Filtering (NCF) on MovieLens.

A deep-learning recommender that replaces classic matrix factorization's dot
product with a learned neural network. Two towers of embeddings (user, item)
are concatenated and passed through an MLP that predicts the rating.

Data expected at: data/ml-latest-small/ratings.csv
(columns: userId, movieId, rating, timestamp)

Usage:
    python scripts/train_ncf.py                     # train + evaluate
    python scripts/train_ncf.py --epochs 20 --embedding-dim 32
    python scripts/train_ncf.py --recommend 1        # top-10 recs for userId=1

Outputs:
    models/ncf_model.pt        (trained weights + id mappings)
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ml-latest-small", "ratings.csv")
MOVIES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ml-latest-small", "movies.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ncf_model.pt")


class RatingsDataset(Dataset):
    def __init__(self, users, items, ratings):
        self.users = torch.tensor(users, dtype=torch.long)
        self.items = torch.tensor(items, dtype=torch.long)
        self.ratings = torch.tensor(ratings, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]


class NCF(nn.Module):
    """
    Two embedding towers (user, item) -> concatenate -> MLP -> predicted rating.
    This is the core idea behind 'Neural Collaborative Filtering' (He et al., 2017),
    simplified to a single MLP tower (no separate GMF branch) for clarity.
    """

    def __init__(self, num_users, num_items, embedding_dim=32, hidden_dims=(64, 32, 16)):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        layers = []
        input_dim = embedding_dim * 2
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_ids, item_ids):
        u = self.user_embedding(user_ids)
        i = self.item_embedding(item_ids)
        x = torch.cat([u, i], dim=-1)
        return self.mlp(x).squeeze(-1)


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run scripts/download_datasets.sh first."
        )
    df = pd.read_csv(DATA_PATH)

    # Map raw userId/movieId (which have gaps) to contiguous 0..N-1 indices
    user_ids = df["userId"].unique()
    item_ids = df["movieId"].unique()
    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {m: i for i, m in enumerate(item_ids)}
    idx2item = {i: m for m, i in item2idx.items()}

    df["user_idx"] = df["userId"].map(user2idx)
    df["item_idx"] = df["movieId"].map(item2idx)

    return df, user2idx, item2idx, idx2item


def train(args):
    df, user2idx, item2idx, idx2item = load_data()

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    train_ds = RatingsDataset(train_df["user_idx"].values, train_df["item_idx"].values, train_df["rating"].values)
    test_ds = RatingsDataset(test_df["user_idx"].values, test_df["item_idx"].values, test_df["rating"].values)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NCF(len(user2idx), len(item2idx), embedding_dim=args.embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    print(f"Training on {device} | users={len(user2idx)} items={len(item2idx)} "
          f"train_rows={len(train_ds)} test_rows={len(test_ds)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for users, items, ratings in train_loader:
            users, items, ratings = users.to(device), items.to(device), ratings.to(device)
            optimizer.zero_grad()
            preds = model(users, items)
            loss = criterion(preds, ratings)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ratings)
        train_rmse = (total_loss / len(train_ds)) ** 0.5

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for users, items, ratings in test_loader:
                users, items, ratings = users.to(device), items.to(device), ratings.to(device)
                preds = model(users, items)
                test_loss += criterion(preds, ratings).item() * len(ratings)
        test_rmse = (test_loss / len(test_ds)) ** 0.5

        print(f"epoch {epoch:2d}/{args.epochs} | train RMSE {train_rmse:.4f} | test RMSE {test_rmse:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "user2idx": user2idx,
        "item2idx": item2idx,
        "idx2item": idx2item,
        "embedding_dim": args.embedding_dim,
    }, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")

    return model, user2idx, item2idx, idx2item, device


def recommend(user_id: int, top_n: int = 10):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found — run training first (no --recommend flag).")

    checkpoint = torch.load(MODEL_PATH, weights_only=False)
    user2idx, item2idx, idx2item = checkpoint["user2idx"], checkpoint["item2idx"], checkpoint["idx2item"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NCF(len(user2idx), len(item2idx), embedding_dim=checkpoint["embedding_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    if user_id not in user2idx:
        raise ValueError(f"userId {user_id} not seen during training.")

    user_idx = user2idx[user_id]
    all_item_idxs = torch.arange(len(item2idx), device=device)
    user_tensor = torch.full_like(all_item_idxs, user_idx)

    with torch.no_grad():
        scores = model(user_tensor, all_item_idxs).cpu().numpy()

    top_indices = np.argsort(-scores)[:top_n]
    movie_ids = [idx2item[i] for i in top_indices]
    predicted_ratings = scores[top_indices]

    movies_df = pd.read_csv(MOVIES_PATH).set_index("movieId") if os.path.exists(MOVIES_PATH) else None

    print(f"\nTop {top_n} recommendations for userId={user_id}:")
    for movie_id, score in zip(movie_ids, predicted_ratings):
        title = movies_df.loc[movie_id, "title"] if movies_df is not None and movie_id in movies_df.index else movie_id
        print(f"  {title}  (predicted rating: {score:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train / use an NCF recommender on MovieLens.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--recommend", type=int, default=None,
                         help="Skip training, load saved model, print top-N recs for this userId.")
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    if args.recommend is not None:
        recommend(args.recommend, top_n=args.top_n)
    else:
        train(args)
