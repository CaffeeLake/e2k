import argparse
import copy
import csv
import hashlib
from collections import Counter, defaultdict

import torch

from torch import nn, Tensor
from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ExponentialLR

from e2k_train.hp import kanas


DIM = 256
SEED = 2  # the best on validation of three
PATIENCE = 4  # epochs without a better validation accuracy before stopping

VOWELS = {
    "a": "ァアカガサザタダナハバパマャヤラヮワ",
    "i": "ィイキギシジチヂニヒビピミリヰ",
    "u": "ゥウクグスズツヅヌフブプムュユルヴ",
    "e": "ェエケゲセゼテデネヘベペメレヱ",
    "o": "ォオコゴソゾトドノホボポモョヨロヲ",
}
VOWELS = {c: v for v, chars in VOWELS.items() for c in chars}
# vowels lengthening the one before: カア, キイ, クウ, ケエ, ケイ, コオ, コウ
LONG = {"aア", "iイ", "uウ", "eエ", "eイ", "oオ", "oウ"}


def split_key(reading: str) -> str:
    """
    folds the spellings of one pronunciation, シュウショク and シューショク,
    so they never end up in different splits
    """
    key, vowel = "", None
    for c in reading.translate(str.maketrans("ヂヅヲ", "ジズオ")):
        if vowel is not None and vowel + c in LONG:
            c = "ー"
        elif c != "ー":
            vowel = VOWELS.get(c)
        key += c
    return key


def split_accent(readings):
    """
    90/5/5 train/val/test indices by a hash of the pronunciation, so a
    pronunciation is in a single split, whatever else is in the data
    """
    train, val, test = [], [], []
    for i, reading in enumerate(readings):
        digest = hashlib.sha256(split_key(reading).encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") % 20
        (test if bucket == 0 else val if bucket == 1 else train).append(i)
    return train, val, test


class AccentPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(kanas[3:]), DIM)  # we don't need the special tokens
        self.rnn = nn.GRU(DIM, DIM, 1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * DIM, 1)

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        """
        x: [B, T] padded, lengths: [B]
        packed, so the padding never reaches the GRU and a batch predicts
        what the runtimes predict for each word on its own
        """
        x = self.emb(x)
        x = pack_padded_sequence(
            x, lengths.cpu().long(), batch_first=True, enforce_sorted=False
        )
        _, h = self.rnn(x)
        h = torch.cat([h[0], h[1]], dim=-1)
        acc = self.head(h)
        acc = acc.squeeze(-1)
        return acc


def read_unidic(path: str):
    """yields (reading, accent core, is a loanword)"""
    with open(path) as f:
        for row in csv.reader(f):
            if row[24] == "*" or row[27] == "*":
                continue
            # the first accent is the most common one
            yield row[24], int(row[27].split(",")[0]), row[16] == "外"


class AccentDataset(Dataset):
    """
    One entry per reading, with its most common accent. UniDic has a row for
    every inflection and spelling of a word, all with the same reading and accent.
    """

    def __init__(self, path: str = "vendor/lex.csv"):
        accents, loans = defaultdict(Counter), set()
        for reading, accent, loan in read_unidic(path):
            accents[reading][accent] += 1
            if loan:
                loans.add(reading)
        self.data = []
        for reading, counter in accents.items():
            accent = counter.most_common(1)[0][0]
            self.data.append((reading, float(accent), float(len(reading))))
        self.loan = [reading in loans for reading in accents]
        self.input_map = {c: i for i, c in enumerate(kanas[3:])}

    def split(self):
        return split_accent([d[0] for d in self.data])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        phoneme, accent_core, accent_length = self.data[index]
        ph_idx = [self.input_map[c] for c in phoneme]
        ph_idx = torch.tensor(ph_idx)
        accent_core = torch.tensor(accent_core)
        accent_length = torch.tensor(accent_length)
        return ph_idx, accent_core, accent_length


def collate_fn(batch):
    ph_idx, accent_core, accent_length = zip(*batch)
    ph_idx = pad_sequence(ph_idx, padding_value=0, batch_first=True)
    accent_core = torch.stack(accent_core)
    accent_length = torch.stack(accent_length)
    accent = accent_core / accent_length
    return ph_idx, accent, accent_core, accent_length


def train(lex: str, output: str):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AccentPredictor().to(device)
    dataset = AccentDataset(lex)
    train_idx, val_idx, _ = dataset.split()
    train_ds, val_ds = Subset(dataset, train_idx), Subset(dataset, val_idx)
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate_fn)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterian = nn.MSELoss()
    epochs = 20
    scheduler = ExponentialLR(optim, 0.9)
    writer = SummaryWriter()
    step = 0
    best, best_epoch, best_state = -1.0, 0, None
    for e in range(1, epochs + 1):
        for ph, acc, _, length in train_dl:
            step += 1
            ph = ph.to(device)
            acc = acc.to(device)
            optim.zero_grad()
            pred_acc = model.forward(ph, length)
            loss = criterian.forward(pred_acc, acc)
            loss.backward()
            optim.step()
            writer.add_scalar("train/loss", loss.item(), step)
        else:
            with torch.no_grad():
                correct = 0
                for ph, _, core, length in val_dl:
                    ph = ph.to(device)
                    core = core.to(device)
                    length = length.to(device)
                    pred_acc = model(ph, length)
                    pred_core = (pred_acc * length).round().long()
                    correct += (pred_core == core.long()).sum().item()
            accuracy = correct / len(val_ds)
            print(f"Epoch {e}, Accuracy: {accuracy:.4f}", flush=True)
            if accuracy > best:
                best, best_epoch = accuracy, e
                best_state = copy.deepcopy(model.state_dict())
            elif e - best_epoch >= PATIENCE:
                break
            scheduler.step()
    print(f"Best epoch {best_epoch}, Accuracy: {best:.4f}")
    torch.save(best_state, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lex", default="vendor/lex.csv")
    parser.add_argument("--output", default="vendor/accent.pth")
    args = parser.parse_args()
    train(args.lex, args.output)
