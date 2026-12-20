import os
import pickle
import sys

from PIL import Image
import torch
import torchvision.transforms as T

try:
    from src.model import ImageCaptioningModel
    import src.vocab as src_vocab_module
except ModuleNotFoundError:
    from model import ImageCaptioningModel
    import vocab as src_vocab_module

sys.modules.setdefault("vocab", src_vocab_module)


class _VocabUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "vocab":
            module = src_vocab_module.__name__
        return super().find_class(module, name)


class CaptionPredictor:
    def __init__(
        self,
        checkpoint_path: str = os.path.join("checkpoints", "caption_model.pth"),
        vocab_path: str = os.path.join("checkpoints", "vocab.pkl"),
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        with open(vocab_path, "rb") as f:
            self.vocab = _VocabUnpickler(f).load()

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model = ImageCaptioningModel(
            embed_dim=ckpt["embed_dim"],
            hidden_dim=ckpt["hidden_dim"],
            vocab_size=ckpt["vocab_size"],
            train_cnn=ckpt.get("train_cnn", False),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        max_len: int = 25,
        method: str = "beam",
        beam_width: int = 3,
    ) -> str:
        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        features = self.model.encoder(tensor)

        if method == "beam" and hasattr(self.model.decoder, "generate_caption_beam"):
            return self.model.decoder.generate_caption_beam(
                features,
                self.vocab,
                beam_width=beam_width,
                max_len=max_len,
            )
        return self.model.decoder.generate_caption(features, self.vocab, max_len=max_len)