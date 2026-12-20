import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class CaptionDataset(Dataset):
    def __init__(self, images_dir: str, captions_file: str, vocab, transform=None):
        self.images_dir = images_dir
        self.vocab = vocab
        self.df = pd.read_csv(captions_file)

        # Expect columns: image, caption (fallback to first two columns if named differently)
        if "image" not in self.df.columns or "caption" not in self.df.columns:
            self.df = self.df.iloc[:, :2].copy()
            self.df.columns = ["image", "caption"]

        self.df = self.df.dropna(subset=["image", "caption"]).reset_index(drop=True)
        self.imgs = self.df["image"].astype(str).tolist()
        self.captions = self.df["caption"].astype(str).tolist()

        self.transform = transform or T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        img_name = self.imgs[index]
        caption = self.captions[index]

        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        numericalized_caption = [self.vocab.stoi["<BOS>"]]
        numericalized_caption += self.vocab.numericalize(caption)
        numericalized_caption.append(self.vocab.stoi["<EOS>"])

        return image, torch.tensor(numericalized_caption, dtype=torch.long)


class CaptionCollate:
    def __init__(self, pad_idx: int):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0].unsqueeze(0) for item in batch]
        imgs = torch.cat(imgs, dim=0)

        targets = [item[1] for item in batch]
        targets = torch.nn.utils.rnn.pad_sequence(
            targets, batch_first=True, padding_value=self.pad_idx
        )
        return imgs, targets