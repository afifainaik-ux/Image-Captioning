import torch
import torch.nn as nn
import torchvision.models as models


class EncoderCNN(nn.Module):
    def __init__(self, embed_dim: int = 256, train_cnn: bool = False):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        modules = list(resnet.children())[:-1]  # Drop FC -> (B, 2048, 1, 1)
        self.backbone = nn.Sequential(*modules)
        self.proj = nn.Linear(resnet.fc.in_features, embed_dim)
        self.bn = nn.BatchNorm1d(embed_dim)
        self.dropout = nn.Dropout(0.5)
        self.train_cnn = train_cnn

        for param in self.backbone.parameters():
            param.requires_grad = train_cnn

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(self.train_cnn and self.training):
            features = self.backbone(images).flatten(1)  # (B, 2048)
        embeddings = self.dropout(self.bn(self.proj(features)))  # (B, embed_dim)
        return embeddings


class DecoderLSTM(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        vocab_size: int,
        num_layers: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        # captions: (B, T) -> e.g. [<BOS>, w1, w2, ..., <EOS>]
        embeddings = self.dropout(self.embedding(captions))  # (B, T, embed_dim)
        inputs = torch.cat([features.unsqueeze(1), embeddings], dim=1)  # (B, T+1, embed_dim)
        hiddens, _ = self.lstm(inputs)  # (B, T+1, hidden_dim)
        outputs = self.fc(hiddens)  # (B, T+1, vocab_size)
        return outputs

    @torch.no_grad()
    def generate_caption(self, features: torch.Tensor, vocab, max_len: int = 25) -> str:
        states = None
        inputs = features.unsqueeze(1)  # (1, 1, embed_dim)
        words = []

        for _ in range(max_len):
            hiddens, states = self.lstm(inputs, states)
            logits = self.fc(hiddens.squeeze(1))  # (1, vocab_size)
            pred_id = logits.argmax(dim=-1).item()

            word = vocab.itos[pred_id]
            if word == "<EOS>":
                break
            if word not in ("<BOS>", "<PAD>"):
                words.append(word)

            inputs = self.dropout(
                self.embedding(torch.tensor([[pred_id]], device=features.device))
            )

        return " ".join(words)


class ImageCaptioningModel(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, vocab_size: int, train_cnn: bool = False):
        super().__init__()
        self.encoder = EncoderCNN(embed_dim=embed_dim, train_cnn=train_cnn)
        self.decoder = DecoderLSTM(embed_dim=embed_dim, hidden_dim=hidden_dim, vocab_size=vocab_size)

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        return self.decoder(features, captions)