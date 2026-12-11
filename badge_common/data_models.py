"""
Utility condivise per dataset, modelli, riproducibilita' e valutazione test
utilizzate dalle cartelle sperimentali senza modificare alcun file della repo originale.
"""

import json
import os
import sys

import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import datasets, transforms

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import resnet
import vgg

ON_KAGGLE = os.path.exists('/kaggle/working')


def default_data_path():
    return '/tmp/badge_data' if ON_KAGGLE else 'data'


def default_out_root(folder_name):
    return os.path.join('/kaggle/working', folder_name) if ON_KAGGLE else folder_name


class FastTensorDataset(Dataset):
    """Dataset in memoria su tensori gia' normalizzati (evita conversioni PIL)."""

    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y

    def __getitem__(self, index):
        return self.X[index], self.Y[index], index

    def __len__(self):
        return len(self.X)


class GrayscaleHandler(Dataset):
    """Handler sicuro per MNIST / FashionMNIST compatibile con ndarray e Tensor."""

    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.X[index], self.Y[index]
        if self.transform is not None:
            arr = x if isinstance(x, np.ndarray) else x.numpy()
            x = Image.fromarray(arr, mode='L')
            x = self.transform(x)
        return x, y, index

    def __len__(self):
        return len(self.X)


class RGBHandler(Dataset):
    """Handler RGB uniforme per CIFAR-10, CIFAR-100 e SVHN in formato (H, W, 3)."""

    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.X[index], self.Y[index]
        if self.transform is not None:
            x = Image.fromarray(x)
            x = self.transform(x)
        return x, y, index

    def __len__(self):
        return len(self.X)


def precompute_tensors(X, Y, raw_handler, transform):
    """Pre-normalizza tutte le immagini in un unico tensore float32 in RAM."""
    ds = raw_handler(X, Y, transform=transform)
    return torch.stack([ds[i][0] for i in range(len(ds))], dim=0)


_DATASET_SPECS = {
    'MNIST': {
        'mean': (0.1307,), 'std': (0.3081,), 'img_size': 28,
        'batch_size': 64, 'handler': GrayscaleHandler, 'allow_hflip': False,
    },
    'FashionMNIST': {
        'mean': (0.1307,), 'std': (0.3081,), 'img_size': 28,
        'batch_size': 64, 'handler': GrayscaleHandler, 'allow_hflip': True,
    },
    'SVHN': {
        'mean': (0.4377, 0.4438, 0.4728), 'std': (0.1980, 0.2010, 0.1970), 'img_size': 32,
        'batch_size': 64, 'handler': RGBHandler, 'allow_hflip': False,
    },
    'CIFAR10': {
        'mean': (0.4914, 0.4822, 0.4465), 'std': (0.2470, 0.2435, 0.2616), 'img_size': 32,
        'batch_size': 128, 'handler': RGBHandler, 'allow_hflip': True,
    },
    'CIFAR100': {
        'mean': (0.5071, 0.4867, 0.4408), 'std': (0.2675, 0.2565, 0.2761), 'img_size': 32,
        'batch_size': 128, 'handler': RGBHandler, 'allow_hflip': True,
    },
}


def load_vision_dataset(name, path, aug=0, num_workers=0):
    """
    Carica MNIST, FashionMNIST, SVHN, CIFAR10 o CIFAR100 tramite torchvision.datasets
    (senza i warning deprecati di dataset.py) e pre-calcola sempre i tensori di eval/query.
    """
    if name not in _DATASET_SPECS:
        raise ValueError(f"Dataset non supportato: {name}")

    spec = _DATASET_SPECS[name]
    ds_dir = os.path.join(path, name)

    if name == 'MNIST':
        tr = datasets.MNIST(ds_dir, train=True, download=True)
        te = datasets.MNIST(ds_dir, train=False, download=True)
        X_tr_raw, Y_tr = tr.data.numpy(), tr.targets.long()
        X_te_raw, Y_te = te.data.numpy(), te.targets.long()
    elif name == 'FashionMNIST':
        tr = datasets.FashionMNIST(ds_dir, train=True, download=True)
        te = datasets.FashionMNIST(ds_dir, train=False, download=True)
        X_tr_raw, Y_tr = tr.data.numpy(), tr.targets.long()
        X_te_raw, Y_te = te.data.numpy(), te.targets.long()
    elif name == 'SVHN':
        tr = datasets.SVHN(ds_dir, split='train', download=True)
        te = datasets.SVHN(ds_dir, split='test', download=True)
        # Porta SVHN da (N, 3, 32, 32) a (N, 32, 32, 3) per condividere RGBHandler
        X_tr_raw = np.transpose(tr.data, (0, 2, 3, 1))
        Y_tr = torch.from_numpy(np.asarray(tr.labels)).long()
        X_te_raw = np.transpose(te.data, (0, 2, 3, 1))
        Y_te = torch.from_numpy(np.asarray(te.labels)).long()
    elif name == 'CIFAR10':
        tr = datasets.CIFAR10(ds_dir, train=True, download=True)
        te = datasets.CIFAR10(ds_dir, train=False, download=True)
        X_tr_raw, Y_tr = tr.data, torch.from_numpy(np.asarray(tr.targets)).long()
        X_te_raw, Y_te = te.data, torch.from_numpy(np.asarray(te.targets)).long()
    else:  # CIFAR100
        tr = datasets.CIFAR100(ds_dir, train=True, download=True)
        te = datasets.CIFAR100(ds_dir, train=False, download=True)
        X_tr_raw, Y_tr = tr.data, torch.from_numpy(np.asarray(tr.targets)).long()
        X_te_raw, Y_te = te.data, torch.from_numpy(np.asarray(te.targets)).long()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(spec['mean'], spec['std']),
    ])
    aug_ops = [transforms.RandomCrop(spec['img_size'], padding=4)]
    if spec['allow_hflip']:
        aug_ops.append(transforms.RandomHorizontalFlip())
    aug_ops.extend([transforms.ToTensor(), transforms.Normalize(spec['mean'], spec['std'])])
    transform_aug = transforms.Compose(aug_ops)

    raw_handler = spec['handler']
    X_tr_eval = precompute_tensors(X_tr_raw, Y_tr, raw_handler, transform_test)
    X_te_eval = precompute_tensors(X_te_raw, Y_te, raw_handler, transform_test)

    if int(aug) == 0:
        X_train_input = X_tr_eval
        train_handler = FastTensorDataset
    else:
        X_train_input = X_tr_raw
        train_handler = raw_handler

    n_classes = int(len(np.unique(Y_tr.numpy())))
    strategy_args = {
        'transform': transform_aug if int(aug) == 1 else transform_test,
        'transformTest': transform_test,
        'loader_tr_args': {'batch_size': spec['batch_size'], 'num_workers': int(num_workers)},
        'loader_te_args': {'batch_size': 1000, 'num_workers': 0},
    }

    return {
        'X_train': X_train_input,
        'Y_train': Y_tr,
        'X_tr_eval': X_tr_eval,
        'X_te_eval': X_te_eval,
        'Y_test': Y_te,
        'train_handler': train_handler,
        'n_classes': n_classes,
        'in_dim': X_tr_raw.shape[1:],
        'strategy_args': strategy_args,
    }


class LinMod(nn.Module):
    """Classificatore lineare con interfaccia (logits, embedding) compatibile con BADGE."""

    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.dim = int(np.prod(in_dim))
        self.lm = nn.Linear(self.dim, int(n_classes))

    def forward(self, x):
        x = x.view(-1, self.dim)
        return self.lm(x), x

    def get_embedding_dim(self):
        return self.dim


class MlpMod(nn.Module):
    """MLP a 1 hidden layer ReLU (come in run.py) con interfaccia (logits, embedding)."""

    def __init__(self, in_dim, n_classes, emb_size=128):
        super().__init__()
        self.embSize = int(emb_size)
        self.dim = int(np.prod(in_dim))
        self.lm1 = nn.Linear(self.dim, self.embSize)
        self.linear = nn.Linear(self.embSize, int(n_classes), bias=False)

    def forward(self, x):
        x = x.view(-1, self.dim)
        emb = F.relu(self.lm1(x))
        return self.linear(emb), emb

    def get_embedding_dim(self):
        return self.embSize


def validate_data_model(data_name, model_name):
    if data_name in ('MNIST', 'FashionMNIST') and model_name in ('resnet', 'vgg'):
        raise ValueError(
            f"{data_name} (1x28x28) richiede --model mlp o lin (resnet/vgg sono per RGB 3x32x32)."
        )


def build_model(model_name, in_dim, n_classes, n_emb=128):
    """Costruisce il modello richiesto riutilizzando resnet.py / vgg.py originali senza modificarli."""
    if model_name == 'mlp':
        return MlpMod(in_dim, n_classes=n_classes, emb_size=n_emb)
    if model_name == 'lin':
        return LinMod(in_dim, n_classes=n_classes)
    if model_name == 'resnet':
        return resnet.ResNet(resnet.BasicBlock, [2, 2, 2, 2], num_classes=int(n_classes))
    if model_name == 'vgg':
        net = vgg.VGG('VGG16')
        if int(n_classes) != 10:
            net.classifier = nn.Linear(net.get_embedding_dim(), int(n_classes))
        return net
    raise ValueError(f"Modello non supportato: {model_name}")


def set_coupled_seed(rep, seed=-1):
    """Imposta seed accoppiato (1000 + rep se seed < 0) per partire dallo stesso Round 0."""
    effective_seed = (1000 + int(rep)) if int(seed) < 0 else int(seed)
    if effective_seed > 0:
        np.random.seed(effective_seed)
        torch.manual_seed(effective_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(effective_seed)
    return effective_seed


def save_run_config(out_dir, opts, effective_seed, tag):
    with open(os.path.join(out_dir, 'config.json'), 'w') as jf:
        cfg_dump = vars(opts).copy()
        cfg_dump['effective_seed'] = effective_seed
        cfg_dump['resolved_tag'] = tag
        json.dump(cfg_dump, jf, indent=2)


def init_labeled_mask(n_pool, n_start):
    idxs_lb = np.zeros(int(n_pool), dtype=bool)
    idxs_tmp = np.arange(int(n_pool))
    np.random.shuffle(idxs_tmp)
    idxs_lb[idxs_tmp[:int(n_start)]] = True
    return idxs_lb


def evaluate_logits(logits, Y_te, n_classes, include_top5=False):
    """Calcola metriche standard sul test set a partire dai logits CPU."""
    loss_val = float(F.cross_entropy(logits, Y_te.long()).item())
    preds = logits.argmax(dim=1).numpy()
    y_true = Y_te.numpy()
    top1 = float((preds == y_true).mean())
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average='macro', zero_division=0)
    res = {
        'acc': top1,
        'loss': loss_val,
        'precision_macro': float(prec),
        'recall_macro': float(rec),
        'f1_macro': float(f1),
        'y_true': y_true,
        'preds': preds,
    }
    if include_top5:
        k_top = min(5, int(n_classes))
        top5_idx = torch.topk(logits, k=k_top, dim=1).indices.numpy()
        res['top5'] = float(np.mean(np.any(top5_idx == y_true[:, None], axis=1)))
    return res
