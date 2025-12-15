# %%
import os
import time
import random
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

import torchvision
import torchvision.transforms as T
from torchvision.datasets import STL10
from torchvision.models import resnet50, ResNet50_Weights

from tqdm.auto import tqdm
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassConfusionMatrix,
)

# %%
warnings.filterwarnings("ignore", category=FutureWarning)

# %%
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

seed_everything(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %%
@dataclass
class CFG:
    data_root: str = "./data"
    img_size: int = 96         
    num_workers: int = 0
    num_classes: int = 10

    # Labeled train/val split (from STL10 "train")
    val_ratio: float = 0.2

    # Supervised Fine-Tuning (baseline)
    sft_epochs: int = 100
    sft_lr: float = 1e-3
    sft_batch_size: int = 256

    # SSL MIM (Masked Image Modeling)
    ssl_m_epochs: int = 100
    ssl_m_lr: float = 3e-4
    ssl_m_batch_size: int = 256
    patch_size: int = 16
    mask_ratio: float = 0.75

    max_train_samples: int = 0    
    max_val_samples: int = 0      
    max_unlabeled_samples: int = 0

cfg = CFG()
os.makedirs(cfg.data_root, exist_ok=True)
cfg

FIG_SAVE_DIR = os.path.join("results", "figures")
os.makedirs(FIG_SAVE_DIR, exist_ok=True)
_figure_save_counter = 0


def _save_figures(prefix: str = "figure"):
    global _figure_save_counter
    fig_nums = plt.get_fignums()
    if not fig_nums:
        return []

    saved_paths = []
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    figures = [plt.figure(num) for num in fig_nums]
    for fig in figures:
        _figure_save_counter += 1
        fname = f"{prefix}_{timestamp}_{_figure_save_counter:03d}.png"
        path = os.path.join(FIG_SAVE_DIR, fname)
        fig.savefig(path, bbox_inches="tight")
        saved_paths.append(path)
        plt.close(fig)

    print(f"Saved figure(s) to: {', '.join(saved_paths)}")
    return saved_paths


def _show_and_save(*args, **kwargs):
    prefix = kwargs.pop("save_prefix", "figure")
    return _save_figures(prefix)


plt.show = _show_and_save

# %% [markdown]
# ## 1) STL-10 class names + helper visualization

# %%
STL10_CLASSES = [
    "airplane", "bird", "car", "cat", "deer",
    "dog", "horse", "monkey", "ship", "truck"
]

def show_random_stl10_examples(dataset, k: int = 8, seed: int = 123):
    random.seed(seed)
    idxs = random.sample(range(len(dataset)), k=min(k, len(dataset)))

    ncols = 4
    nrows = int(np.ceil(len(idxs) / ncols))
    plt.figure(figsize=(4 * ncols, 4 * nrows))

    for i, idx in enumerate(idxs, start=1):
        img, y = dataset[idx]
        # If transformed, img is Tensor; otherwise PIL
        if isinstance(img, torch.Tensor):
            img_np = img.detach().cpu().permute(1, 2, 0).numpy()
            img_np = np.clip(img_np, 0, 1)
        else:
            img_np = np.array(img)

        ax = plt.subplot(nrows, ncols, i)
        ax.imshow(img_np)
        ax.axis("off")

        if y is None or (isinstance(y, int) and y < 0):
            title = f"idx={idx} | unlabeled"
        else:
            title = f"idx={idx} | label={y} ({STL10_CLASSES[int(y)]})"
        ax.set_title(title)

    plt.tight_layout()
    plt.show()


def _extract_labels(dataset):
    """
    Returns numpy array of labels for a dataset or subset without invoking transforms.
    """
    if isinstance(dataset, Subset):
        base = dataset.dataset
        indices = dataset.indices
        if hasattr(base, "labels"):
            labels = np.array(base.labels)
            return labels[indices]
        return np.array([base[i][1] for i in indices])
    if hasattr(dataset, "labels"):
        return np.array(dataset.labels)
    return np.array([dataset[i][1] for i in range(len(dataset))])


def compute_class_distribution(dataset, num_classes: int):
    labels = _extract_labels(dataset).astype(int)
    return np.bincount(labels, minlength=num_classes)

# %% [markdown]
# ## 2) Data: STL-10 download + labeled train/val split + unlabeled set for SSL

# %%
weights = ResNet50_Weights.IMAGENET1K_V2
mean, std = weights.transforms().mean, weights.transforms().std

train_tf = T.Compose([
    T.RandomResizedCrop(cfg.img_size, scale=(0.5, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=mean, std=std),
])

val_tf = T.Compose([
    T.Resize(int(cfg.img_size * 1.15)),
    T.CenterCrop(cfg.img_size),
    T.ToTensor(),
    T.Normalize(mean=mean, std=std),
])

viz_tf = T.Compose([
    T.Resize(cfg.img_size),
    T.ToTensor(),
])

stl_train_full = STL10(root=cfg.data_root, split="train", download=True, transform=train_tf)
stl_test       = STL10(root=cfg.data_root, split="test",  download=True, transform=val_tf)

num_train = len(stl_train_full)
indices = list(range(num_train))
random.shuffle(indices)
val_size = int(cfg.val_ratio * num_train)
val_indices = indices[:val_size]
train_indices = indices[val_size:]

if cfg.max_train_samples and cfg.max_train_samples > 0:
    train_indices = train_indices[:cfg.max_train_samples]
if cfg.max_val_samples and cfg.max_val_samples > 0:
    val_indices = val_indices[:cfg.max_val_samples]

stl_train = Subset(stl_train_full, train_indices)

stl_train_for_val = STL10(root=cfg.data_root, split="train", download=False, transform=val_tf)
stl_val = Subset(stl_train_for_val, val_indices)

print(f"Labeled train: {len(stl_train)} | val: {len(stl_val)} | test: {len(stl_test)}")

# %%
stl_train_viz = STL10(root=cfg.data_root, split="train", download=False, transform=viz_tf)
show_random_stl10_examples(stl_train_viz, k=8, seed=123)

# %% [markdown]
# ## 3) DataLoaders (train + validation + test)

# %%
train_loader = DataLoader(
    stl_train,
    batch_size=cfg.sft_batch_size,
    shuffle=True,
    num_workers=cfg.num_workers,
    pin_memory=True,
    drop_last=True,
)

val_loader = DataLoader(
    stl_val,
    batch_size=cfg.sft_batch_size,
    shuffle=False,
    num_workers=cfg.num_workers,
    pin_memory=True,
    drop_last=False,
)

test_loader = DataLoader(
    stl_test,
    batch_size=cfg.sft_batch_size,
    shuffle=False,
    num_workers=cfg.num_workers,
    pin_memory=True,
    drop_last=False,
)

# %% [markdown]
# ## 4) Train/Eval utilities (single-label multiclass: CrossEntropy + accuracy/F1)

# %%
def plot_history(hist: Dict[str, List[float]], title: str):
    epochs = range(1, len(hist["train_acc"]) + 1)

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, hist["train_acc"], label="train_acc")
    plt.plot(epochs, hist["val_acc"],   label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title + " - Accuracy")
    plt.legend()
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, hist["train_f1"], label="train_f1")
    plt.plot(epochs, hist["val_f1"],   label="val_f1")
    plt.xlabel("Epoch")
    plt.ylabel("F1 (macro)")
    plt.title(title + " - F1")
    plt.legend()
    plt.show()

# %%
@torch.no_grad()
def evaluate_multiclass(model, loader, num_classes: int, epoch: int, total_epochs: int, tag: str = "val"):
    model.eval()
    acc = MulticlassAccuracy(num_classes=num_classes).to(device)
    f1  = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    ce  = nn.CrossEntropyLoss()

    total_loss = 0.0
    n = 0

    pbar = tqdm(loader, desc=f"[{tag.upper()}] Epoch {epoch}/{total_epochs}", leave=False)
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = ce(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        preds = torch.argmax(logits, dim=1)
        acc.update(preds, y)
        f1.update(preds, y)

        pbar.set_postfix({
            "loss": f"{(total_loss/n):.4f}",
            "acc":  f"{acc.compute().item():.4f}",
            "f1":   f"{f1.compute().item():.4f}",
        })

    return {"loss": total_loss / n, "acc": acc.compute().item(), "f1": f1.compute().item()}

# %%
def train_one_epoch_multiclass(model, loader, optimizer, num_classes: int, epoch: int, total_epochs: int):
    model.train()
    acc = MulticlassAccuracy(num_classes=num_classes).to(device)
    f1  = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    ce  = nn.CrossEntropyLoss()

    total_loss = 0.0
    n = 0

    # If this is a linear eval wrapper, keep encoder in eval to avoid BN running-stat updates.
    if hasattr(model, "encoder"):
        model.encoder.eval()

    pbar = tqdm(loader, desc=f"[SFT] Epoch {epoch}/{total_epochs} - train", leave=False)
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = ce(logits, y)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        preds = torch.argmax(logits, dim=1)
        acc.update(preds, y)
        f1.update(preds, y)

        pbar.set_postfix({
            "loss": f"{(total_loss/n):.4f}",
            "acc":  f"{acc.compute().item():.4f}",
            "f1":   f"{f1.compute().item():.4f}",
        })

    return {"loss": total_loss / n, "acc": acc.compute().item(), "f1": f1.compute().item()}

# %% [markdown]
# ## 5) Visualization: random predictions (top-k)

# %%
def unnormalize(img_t: torch.Tensor, mean, std):
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t  = torch.tensor(std).view(3, 1, 1)
    x = img_t.detach().cpu() * std_t + mean_t
    x = x.clamp(0, 1)
    return x.permute(1, 2, 0).numpy()

@torch.no_grad()
def show_random_predictions(
    model: nn.Module,
    dataset: Dataset,
    k: int = 8,
    topk: int = 5,
    seed: int = 123,
    title: str = ""
):
    model.eval()
    random.seed(seed)
    idxs = random.sample(range(len(dataset)), k=min(k, len(dataset)))

    ncols = 4
    nrows = int(np.ceil(len(idxs) / ncols))
    plt.figure(figsize=(4 * ncols, 4 * nrows))

    for i, idx in enumerate(idxs, start=1):
        x, y = dataset[idx]
        x_in = x.unsqueeze(0).to(device)

        logits = model(x_in).squeeze(0)
        probs = torch.softmax(logits, dim=0).detach().cpu()

        top_vals, top_idx = torch.topk(probs, k=min(topk, probs.numel()))
        pred_text = ", ".join([f"{STL10_CLASSES[j.item()]}:{top_vals[t].item():.2f}" for t, j in enumerate(top_idx)])

        img_np = unnormalize(x, mean, std)
        ax = plt.subplot(nrows, ncols, i)
        ax.imshow(img_np)
        ax.axis("off")
        gt = STL10_CLASSES[int(y)]
        ax.set_title(f"{title} | idx={idx} | GT={gt}\nPred: {pred_text}")

    plt.tight_layout()
    plt.show()


@torch.no_grad()
def compute_confusion_matrix(model: nn.Module, loader: DataLoader, num_classes: int):
    metric = MulticlassConfusionMatrix(num_classes=num_classes).to(device)
    model.eval()
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        metric.update(preds, y)
    return metric.compute().detach().cpu().numpy()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str):
    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            color = "white" if value > thresh else "black"
            plt.text(j, i, value, horizontalalignment="center", color=color)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.show()


def plot_dataset_distribution(distributions: Dict[str, np.ndarray], class_names: List[str], title: str):
    plt.figure(figsize=(9, 5))
    x = np.arange(len(class_names))
    width = 0.25
    offsets = np.linspace(-(width*(len(distributions)-1)/2), width*(len(distributions)-1)/2, len(distributions))

    for offset, (name, counts) in zip(offsets, distributions.items()):
        plt.bar(x + offset, counts, width=width, label=name)

    plt.xticks(x, class_names, rotation=45, ha="right")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 6) Supervised Fine-Tuning (ResNet50 pretrained) + validation scores

# %%
def build_resnet(pretrained: bool = True):
    if pretrained:
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    else:
        m = resnet50(weights=None)
    return m

def replace_fc(model: nn.Module, num_classes: int):
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

# %%
sft_model = replace_fc(build_resnet(pretrained=True), cfg.num_classes).to(device)

for p in sft_model.parameters():
    p.requires_grad = False
for p in sft_model.fc.parameters():
    p.requires_grad = True

sft_opt = torch.optim.AdamW(sft_model.fc.parameters(), lr=cfg.sft_lr)

# %%
sft_hist = {"train_loss": [], "train_acc": [], "train_f1": [],
            "val_loss": [],   "val_acc": [],   "val_f1": []}

epoch_pbar = tqdm(range(1, cfg.sft_epochs + 1), desc="SFT (Head-only) Training", leave=True)
for e in epoch_pbar:
    t0 = time.time()

    train_m = train_one_epoch_multiclass(sft_model, train_loader, sft_opt, cfg.num_classes, e, cfg.sft_epochs)
    val_m   = evaluate_multiclass(sft_model, val_loader, cfg.num_classes, e, cfg.sft_epochs, tag="val")

    dt = time.time() - t0

    for k in ["loss", "acc", "f1"]:
        sft_hist[f"train_{k}"].append(train_m[k])
        sft_hist[f"val_{k}"].append(val_m[k])

    epoch_pbar.set_postfix({
        "train_acc": f"{train_m['acc']:.4f}",
        "val_acc":   f"{val_m['acc']:.4f}",
        "train_f1":  f"{train_m['f1']:.4f}",
        "val_f1":    f"{val_m['f1']:.4f}",
        "sec":       f"{dt:.1f}"
    })

# %%
plot_history(sft_hist, "STL10 SFT (Head-only)")

# %%
show_random_predictions(
    model=sft_model,
    dataset=stl_val,
    k=8,
    topk=5,
    seed=123,
    title="SFT"
)

class ResNetEncoder(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        m = build_resnet(pretrained=pretrained)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 2048

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return x

# %% [markdown]
# ## 7) SSL MIM (Masked Image Modeling) pretrain on STL-10 unlabeled images

# %%
def patch_mask(img: torch.Tensor, patch_size: int, mask_ratio: float):
    """
    img: (3,H,W) normalized tensor
    returns masked_img, mask (gh,gw) bool (True = masked)
    """
    _, H, W = img.shape
    gh, gw = H // patch_size, W // patch_size
    num_patches = gh * gw
    num_mask = int(mask_ratio * num_patches)

    mask = torch.zeros(num_patches, dtype=torch.bool)
    perm = torch.randperm(num_patches)
    mask[perm[:num_mask]] = True
    mask = mask.view(gh, gw)

    masked = img.clone()
    for i in range(gh):
        for j in range(gw):
            if mask[i, j]:
                masked[:, i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size] = 0.0
    return masked, mask

class MIMDatasetSTL(Dataset):
    """
    Uses STL10 unlabeled split for MIM:
      returns masked_img, original_img, mask
    """
    def __init__(self, root: str, base_tf, patch_size: int, mask_ratio: float, max_samples: int = 0):
        self.ds = STL10(root=root, split="unlabeled", download=True, transform=None)
        self.base_tf = base_tf
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.indices = list(range(len(self.ds)))
        if max_samples and max_samples > 0:
            self.indices = self.indices[:max_samples]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, _ = self.ds[self.indices[i]]
        img_t = self.base_tf(img)
        masked, mask = patch_mask(img_t, self.patch_size, self.mask_ratio)
        return masked, img_t, mask

# %%
mim_base_tf = T.Compose([
    T.RandomResizedCrop(cfg.img_size, scale=(0.5, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=mean, std=std),
])

ssl_mim_ds = MIMDatasetSTL(
    root=cfg.data_root,
    base_tf=mim_base_tf,
    patch_size=cfg.patch_size,
    mask_ratio=cfg.mask_ratio,
    max_samples=cfg.max_unlabeled_samples
)

ssl_mim_loader = DataLoader(
    ssl_mim_ds,
    batch_size=cfg.ssl_m_batch_size,
    shuffle=True,
    num_workers=cfg.num_workers,
    pin_memory=True,
    drop_last=len(ssl_mim_ds) >= cfg.ssl_m_batch_size,
)

# %%
class MIMModel(nn.Module):
    def __init__(self, encoder: ResNetEncoder, img_size: int):
        super().__init__()
        self.encoder = encoder
        self.dec = nn.Sequential(
            nn.Linear(encoder.out_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 3 * img_size * img_size),
        )
        self.img_size = img_size

    def forward(self, x):
        h = self.encoder(x)
        out = self.dec(h).view(-1, 3, self.img_size, self.img_size)
        return out

def mim_loss_unfold(recon, target, mask, patch_size: int):
    """
    recon/target: (B,3,H,W)
    mask: (B,gh,gw) bool
    Computes MSE over masked patches only using unfold (vectorized).
    """
    B, _, H, W = recon.shape
    gh, gw = H // patch_size, W // patch_size
    mask_flat = mask.view(B, gh * gw) 

    r = F.unfold(recon, kernel_size=patch_size, stride=patch_size)  
    t = F.unfold(target, kernel_size=patch_size, stride=patch_size) 

    mse_per_patch = ((r - t) ** 2).mean(dim=1)  
    masked_vals = mse_per_patch[mask_flat]
    if masked_vals.numel() == 0:
        return mse_per_patch.mean()
    return masked_vals.mean()

# %%
ssl_m_encoder = ResNetEncoder(pretrained=False).to(device)
mim_model = MIMModel(ssl_m_encoder, cfg.img_size).to(device)
mim_opt = torch.optim.AdamW(mim_model.parameters(), lr=cfg.ssl_m_lr)

mim_losses = []

epoch_pbar = tqdm(range(1, cfg.ssl_m_epochs + 1), desc="SSL-MIM Pretraining (STL10 unlabeled)", leave=True)
for e in epoch_pbar:
    mim_model.train()
    total = 0.0
    n = 0

    step_pbar = tqdm(ssl_mim_loader, desc=f"[SSL-MIM] Epoch {e}/{cfg.ssl_m_epochs}", leave=False)
    for masked, original, mask in step_pbar:
        masked = masked.to(device)
        original = original.to(device)
        mask = mask.to(device)

        mim_opt.zero_grad(set_to_none=True)
        recon = mim_model(masked)
        loss = mim_loss_unfold(recon, original, mask, cfg.patch_size)
        loss.backward()
        mim_opt.step()

        bs = masked.size(0)
        total += loss.item() * bs
        n += bs
        step_pbar.set_postfix({"loss": f"{(total/n):.4f}"})

    if n == 0:
        warnings.warn(
            "SSL MIM loader yielded no batches; reduce batch size or increase samples."
        )
        mim_losses.append(float("nan"))
        continue
    avg = total / n
    mim_losses.append(avg)
    epoch_pbar.set_postfix({"epoch_loss": f"{avg:.4f}"})

# %%
plt.figure(figsize=(7, 4))
plt.plot(range(1, len(mim_losses) + 1), mim_losses)
plt.xlabel("Epoch")
plt.ylabel("Masked reconstruction loss")
plt.title("SSL MIM Pretraining Loss (STL10 unlabeled)")
plt.show()

# %% [markdown]
# ## 8) Linear evaluation for SSL-MIM encoder (train head on STL10 labeled, validate)

# %%
class LinearEvalModel(nn.Module):
    def __init__(self, encoder: ResNetEncoder, num_classes: int):
        super().__init__()
        self.encoder = encoder
        self.fc = nn.Linear(encoder.out_dim, num_classes)

    def forward(self, x):
        h = self.encoder(x)
        return self.fc(h)


for p in ssl_m_encoder.parameters():
    p.requires_grad = False

ssl_m_eval = LinearEvalModel(ssl_m_encoder, cfg.num_classes).to(device)
ssl_m_eval_opt = torch.optim.AdamW(ssl_m_eval.fc.parameters(), lr=cfg.sft_lr)

ssl_m_hist = {"train_loss": [], "train_acc": [], "train_f1": [],
              "val_loss": [],   "val_acc": [],   "val_f1": []}

epoch_pbar = tqdm(range(1, cfg.sft_epochs + 1), desc="SSL-MIM Linear Eval", leave=True)
for e in epoch_pbar:
    train_m = train_one_epoch_multiclass(ssl_m_eval, train_loader, ssl_m_eval_opt, cfg.num_classes, e, cfg.sft_epochs)
    val_m   = evaluate_multiclass(ssl_m_eval, val_loader, cfg.num_classes, e, cfg.sft_epochs, tag="val")

    for k in ["loss", "acc", "f1"]:
        ssl_m_hist[f"train_{k}"].append(train_m[k])
        ssl_m_hist[f"val_{k}"].append(val_m[k])

    epoch_pbar.set_postfix({
        "train_acc": f"{train_m['acc']:.4f}",
        "val_acc":   f"{val_m['acc']:.4f}",
        "train_f1":  f"{train_m['f1']:.4f}",
        "val_f1":    f"{val_m['f1']:.4f}",
    })

# %%
plot_history(ssl_m_hist, "SSL-MIM -> Linear Eval (STL10)")

# %%
show_random_predictions(
    model=ssl_m_eval,
    dataset=stl_val,
    k=8,
    topk=5,
    seed=123,
    title="SSL-MIM LinearEval"
)

# %% [markdown]
# ## 9) Compare validation curves across SFT vs SSL-MIM

# %%
def compare_curves(hist_a, hist_b, labels=("SFT", "SSL-MIM")):
    epochs = range(1, len(hist_a["val_acc"]) + 1)

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, hist_a["val_acc"], label=labels[0])
    plt.plot(epochs, hist_b["val_acc"], label=labels[1])
    plt.xlabel("Epoch")
    plt.ylabel("Val Accuracy")
    plt.title("Validation Accuracy Comparison (STL10)")
    plt.legend()
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, hist_a["val_f1"], label=labels[0])
    plt.plot(epochs, hist_b["val_f1"], label=labels[1])
    plt.xlabel("Epoch")
    plt.ylabel("Val F1 (macro)")
    plt.title("Validation F1 Comparison (STL10)")
    plt.legend()
    plt.show()

compare_curves(sft_hist, ssl_m_hist)

# %% [markdown]
# ## 10) Optional: final evaluation on STL10 test split (for each model)

# %%
test_sft = evaluate_multiclass(sft_model,   test_loader, cfg.num_classes, 1, 1, tag="test")
test_m   = evaluate_multiclass(ssl_m_eval,  test_loader, cfg.num_classes, 1, 1, tag="test")

print("Test metrics:")
print(f"  SFT (head-only)         acc={test_sft['acc']:.4f} | f1={test_sft['f1']:.4f}")
print(f"  SSL-MIM LinearEval      acc={test_m['acc']:.4f} | f1={test_m['f1']:.4f}")

# %% [markdown]
# ## 11) Confusion matrices on STL10 test split

# %%
cm_sft = compute_confusion_matrix(sft_model, test_loader, cfg.num_classes)
cm_mim = compute_confusion_matrix(ssl_m_eval, test_loader, cfg.num_classes)

plot_confusion_matrix(cm_sft, STL10_CLASSES, "SFT Test Confusion Matrix")
plot_confusion_matrix(cm_mim, STL10_CLASSES, "SSL-MIM LinearEval Test Confusion Matrix")

# %% [markdown]
# ## 12) Class distribution across datasets

# %%
train_counts = compute_class_distribution(stl_train, cfg.num_classes)
val_counts = compute_class_distribution(stl_val, cfg.num_classes)
test_counts = compute_class_distribution(stl_test, cfg.num_classes)

plot_dataset_distribution(
    {"Train": train_counts, "Val": val_counts, "Test": test_counts},
    STL10_CLASSES,
    "STL10 Label Distribution (Train/Val/Test splits)"
)

# %% [markdown]
# ## 13) Continue supervised training of SSL-MIM encoder (full fine-tuning)

# %%
ssl_m_finetune = LinearEvalModel(ssl_m_encoder, cfg.num_classes).to(device)
ssl_m_finetune.load_state_dict(ssl_m_eval.state_dict())

# Unfreeze encoder for end-to-end fine-tuning
for p in ssl_m_finetune.encoder.parameters():
    p.requires_grad = True

ssl_m_ft_opt = torch.optim.AdamW(ssl_m_finetune.parameters(), lr=cfg.sft_lr)

ssl_m_ft_hist = {"train_loss": [], "train_acc": [], "train_f1": [],
                 "val_loss": [],   "val_acc": [],   "val_f1": []}

ft_epochs = cfg.sft_epochs
epoch_pbar = tqdm(range(1, ft_epochs + 1), desc="SSL-MIM Fine-Tune (supervised)", leave=True)
for e in epoch_pbar:
    ssl_m_finetune.train()
    train_acc = MulticlassAccuracy(num_classes=cfg.num_classes).to(device)
    train_f1 = MulticlassF1Score(num_classes=cfg.num_classes, average="macro").to(device)
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0

    train_pbar = tqdm(train_loader, desc=f"[FineTune] Epoch {e}/{ft_epochs}", leave=False)
    for x, y in train_pbar:
        x = x.to(device)
        y = y.to(device)
        ssl_m_ft_opt.zero_grad(set_to_none=True)
        logits = ssl_m_finetune(x)
        loss = ce(logits, y)
        loss.backward()
        ssl_m_ft_opt.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        preds = torch.argmax(logits, dim=1)
        train_acc.update(preds, y)
        train_f1.update(preds, y)
        train_pbar.set_postfix({
            "loss": f"{(total_loss / max(n, 1)):.4f}",
            "acc":  f"{train_acc.compute().item():.4f}",
            "f1":   f"{train_f1.compute().item():.4f}",
        })

    train_m = {
        "loss": total_loss / max(n, 1),
        "acc": train_acc.compute().item(),
        "f1": train_f1.compute().item(),
    }

    val_m = evaluate_multiclass(
        ssl_m_finetune, val_loader, cfg.num_classes, e, ft_epochs, tag="val"
    )

    for k in ["loss", "acc", "f1"]:
        ssl_m_ft_hist[f"train_{k}"].append(train_m[k])
        ssl_m_ft_hist[f"val_{k}"].append(val_m[k])

    epoch_pbar.set_postfix({
        "train_acc": f"{train_m['acc']:.4f}",
        "val_acc":   f"{val_m['acc']:.4f}",
        "train_f1":  f"{train_m['f1']:.4f}",
        "val_f1":    f"{val_m['f1']:.4f}",
    })

# %%
plot_history(ssl_m_ft_hist, "SSL-MIM Fine-Tuned (Full Model)")

# %%
test_m_ft = evaluate_multiclass(ssl_m_finetune, test_loader, cfg.num_classes, 1, 1, tag="test")
print(f"SSL-MIM Fine-Tuned Test acc={test_m_ft['acc']:.4f} | f1={test_m_ft['f1']:.4f}")

# %% [markdown]
# ## 14) Compare models (SFT head-only vs SSL-MIM linear vs SSL-MIM fine-tuned)

# %%
def compare_three_curves(
    hist_a,
    hist_b,
    hist_c,
    labels=("SFT", "SSL-MIM Linear", "SSL-MIM FineTune"),
    save_prefix: str = "compare_three",
):
    epochs = range(1, len(hist_a["val_acc"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, hist_a["val_acc"], label=labels[0])
    plt.plot(epochs, hist_b["val_acc"], label=labels[1])
    plt.plot(epochs, hist_c["val_acc"], label=labels[2])
    plt.xlabel("Epoch")
    plt.ylabel("Val Accuracy")
    plt.title("Validation Accuracy Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show(save_prefix=f"{save_prefix}_val_acc")

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, hist_a["val_f1"], label=labels[0])
    plt.plot(epochs, hist_b["val_f1"], label=labels[1])
    plt.plot(epochs, hist_c["val_f1"], label=labels[2])
    plt.xlabel("Epoch")
    plt.ylabel("Val F1 (macro)")
    plt.title("Validation F1 Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show(save_prefix=f"{save_prefix}_val_f1")


compare_three_curves(sft_hist, ssl_m_hist, ssl_m_ft_hist)

# %% [markdown]
# ## 15) Confusion matrix for SSL-MIM fine-tuned model

# %%
cm_mim_ft = compute_confusion_matrix(ssl_m_finetune, test_loader, cfg.num_classes)
plot_confusion_matrix(cm_mim_ft, STL10_CLASSES, "SSL-MIM Fine-Tuned Test Confusion Matrix")

# %% [markdown]
# ## 16) Final score comparison

# %%
summary_rows = [
    ("SFT (head-only)", test_sft["acc"], test_sft["f1"]),
    ("SSL-MIM LinearEval", test_m["acc"], test_m["f1"]),
    ("SSL-MIM Fine-Tuned", test_m_ft["acc"], test_m_ft["f1"]),
]

print("Final Test Metrics Comparison")
for name, acc, f1 in summary_rows:
    print(f"{name:>22}: acc={acc:.4f} | f1={f1:.4f}")

# %%
