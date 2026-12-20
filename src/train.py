import os
import pickle
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vocab import Vocabulary
from dataset import CaptionDataset, CaptionCollate
from model import ImageCaptioningModel


def main():
    images_dir = os.path.join("data", "images")
    captions_file = os.path.join("data", "captions.txt")
    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    embed_dim = 256
    hidden_dim = 256
    freq_threshold = 5
    batch_size = 32
    num_epochs = 5
    learning_rate = 3e-4
    train_cnn = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load captions & build vocabulary
    df = pd.read_csv(captions_file)
    if "image" not in df.columns or "caption" not in df.columns:
        df = df.iloc[:, :2].copy()
        df.columns = ["image", "caption"]
    df = df.dropna(subset=["image", "caption"]).reset_index(drop=True)

    vocab = Vocabulary(freq_threshold=freq_threshold)
    vocab.build_vocabulary(df["caption"].astype(str).tolist())

    vocab_path = os.path.join(save_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"Vocabulary size: {len(vocab)} (saved to {vocab_path})")

    # 2. Dataset & DataLoader
    dataset = CaptionDataset(
        images_dir=images_dir,
        captions_file=captions_file,
        vocab=vocab,
    )
    pad_idx = vocab.stoi["<PAD>"]
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows/VS Code safe default
        collate_fn=CaptionCollate(pad_idx=pad_idx),
    )

    # 3. Model, Loss, Optimizer
    model = ImageCaptioningModel(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        vocab_size=len(vocab),
        train_cnn=train_cnn,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.decoder.parameters(), lr=learning_rate)

    # 4. Training loop
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0

        for imgs, targets in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            # outputs: (B, T+1, vocab_size)
            # targets: (B, T) -> [<BOS>, w1, w2, ..., <EOS>]
            outputs = model(imgs, targets[:, :-1])

            # Align outputs[:, 1:, :] with targets[:, 1:] (skip <BOS> prediction at step 0)
            logits = outputs[:, 1:, :].reshape(-1, len(vocab))
            gold = targets[:, 1:].reshape(-1)

            loss = criterion(logits, gold)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch [{epoch}/{num_epochs}] - Loss: {avg_loss:.4f}")

        ckpt_path = os.path.join(save_dir, "caption_model.pth")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "embed_dim": embed_dim,
                "hidden_dim": hidden_dim,
                "vocab_size": len(vocab),
                "train_cnn": train_cnn,
            },
            ckpt_path,
        )

    print("Training complete.")


if __name__ == "__main__":
    main()