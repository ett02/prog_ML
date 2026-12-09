"""
Modulo standalone e non invasivo per studiare l'effetto di:
- Cold-Starting (riaddestramento da zero a ogni round) vs Warm-Starting (fine-tuning
  riutilizzando i pesi e i buffer di BatchNorm del round precedente);
- Disattivazione vs Attivazione della Data Augmentation standard;
esclusivamente sull'algoritmo BADGE.

Carica Strategy direttamente da query_strategies/strategy.py tramite importlib
per non modificare alcun file originale ed evitare gli import legacy (torchfile)
di query_strategies/__init__.py.
"""

from copy import deepcopy
import importlib.util
import os
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_STRAT_PATH = os.path.join(_REPO_ROOT, 'query_strategies', 'strategy.py')
_spec = importlib.util.spec_from_file_location('_orig_strategy_warmstart', _STRAT_PATH)
_orig_strategy_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig_strategy_mod)
Strategy = _orig_strategy_mod.Strategy


class FastEvalTensorDataset(Dataset):
    """Dataset in memoria per inferenza ed estrazione embedding veloce (senza PIL)."""

    def __init__(self, X_tensor, Y_tensor):
        self.X = X_tensor
        self.Y = Y_tensor

    def __getitem__(self, index):
        return self.X[index], self.Y[index], index

    def __len__(self):
        return len(self.X)


def _full_weight_reset(m):
    """Reset completo di Conv2d, Linear e BatchNorm2d (pesi + running_mean/var)."""
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.reset_parameters()
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        m.reset_running_stats()
        if m.affine:
            m.reset_parameters()


def _euclidean_distance(res_probs, prob_norms_sq, embs, emb_norms_sq, idx_c):
    cp_vec = res_probs[idx_c]
    cp_sq = prob_norms_sq[idx_c]
    cz_vec = embs[idx_c]
    cz_sq = emb_norms_sq[idx_c]
    dist_sq = prob_norms_sq * emb_norms_sq + cp_sq * cz_sq - 2.0 * (res_probs @ cp_vec) * (embs @ cz_vec)
    return np.sqrt(np.clip(dist_sq, a_min=0.0, a_max=None))


class WarmColdBadgeSampling(Strategy):
    """
    Implementazione strumentata di BADGE (k-means++ euclideo fattorizzato Zhang et al.)
    con gestione esplicita del regime di addestramento:
      - train_mode = 'cold': a ogni round clona e re-inizializza integralmente la rete
                             (inclusi i layer BatchNorm2d) addestrandola da zero.
      - train_mode = 'warm': al Round 0 parte dallo stesso modello iniziale del cold-start,
                             e nei round >= 1 mantiene i pesi del round precedente eseguendo
                             fine-tuning con almeno min_epochs_warm epoche garantite.
    """

    def __init__(self, X_train, Y, idxs_lb, net, train_handler, args, X_eval_tensor=None, train_mode='cold'):
        super().__init__(X_train, Y, idxs_lb, net, train_handler, args)
        if train_mode not in ('cold', 'warm'):
            raise ValueError(f"train_mode deve essere 'cold' o 'warm', ricevuto: {train_mode}")
        self.train_mode = train_mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_classes = int(len(np.unique(self.Y.numpy() if isinstance(self.Y, torch.Tensor) else self.Y)))
        self._init_net_template = deepcopy(net)
        self.X_eval_tensor = X_eval_tensor
        self.clf = None
        self.last_query_stats = {}

    def _train_one_epoch(self, loader_tr, optimizer):
        self.clf.train()
        correct = 0.0
        total_loss = 0.0
        n_samples = len(loader_tr.dataset)
        for x, y, _ in loader_tr:
            x = x.to(self.device)
            y = y.to(self.device)
            optimizer.zero_grad()
            out, _ = self.clf(x)
            loss = F.cross_entropy(out, y)
            correct += torch.sum((torch.max(out, 1)[1] == y).float()).item()
            total_loss += loss.item() * len(y)
            loss.backward()
            for p in filter(lambda p: p.grad is not None, self.clf.parameters()):
                p.grad.data.clamp_(min=-0.1, max=0.1)
            optimizer.step()
        return correct / max(n_samples, 1), total_loss / max(n_samples, 1)

    def train_round(
        self,
        round_idx=0,
        max_epochs_cold=120,
        min_epochs_warm=20,
        max_epochs_warm=60,
        patience=25,
        warm_lr_factor=0.5,
        verbose=False,
    ):
        """
        Esegue l'addestramento al round corrente rispettando train_mode ('cold' vs 'warm').
        Restituisce: (epochs_run, final_train_acc, final_train_loss).
        """
        is_warm_finetune = (self.train_mode == 'warm' and round_idx > 0 and self.clf is not None)

        if not is_warm_finetune:
            self.clf = deepcopy(self._init_net_template).apply(_full_weight_reset).to(self.device)
            lr_eff = float(self.args['lr'])
            min_ep = 1
            max_ep = int(max_epochs_cold)
        else:
            lr_eff = float(self.args['lr']) * float(warm_lr_factor)
            min_ep = int(min_epochs_warm)
            max_ep = int(max_epochs_warm)

        optimizer = optim.Adam(self.clf.parameters(), lr=lr_eff, weight_decay=0)

        idxs_train = np.arange(self.n_pool)[self.idxs_lb]
        y_np = self.Y.numpy() if isinstance(self.Y, torch.Tensor) else np.asarray(self.Y)
        ds_tr = self.handler(
            self.X[idxs_train],
            torch.as_tensor(y_np[idxs_train]).long(),
            transform=self.args['transform'],
        )
        loader_tr = DataLoader(ds_tr, shuffle=True, **self.args['loader_tr_args'])

        best_acc = 0.0
        attempts = 0
        epoch = 0
        acc_current = 0.0
        loss_current = 0.0
        model_type = self.args.get('modelType', '')

        while True:
            epoch += 1
            acc_current, loss_current = self._train_one_epoch(loader_tr, optimizer)

            if acc_current > best_acc + 1e-4:
                best_acc = acc_current
                attempts = 0
            else:
                attempts += 1

            if verbose:
                mode_lbl = 'WARM' if is_warm_finetune else 'COLD'
                print(f"[{mode_lbl}] ep={epoch} att={attempts} tr_acc={acc_current:.4f} tr_loss={loss_current:.4f}", flush=True)

            if (not is_warm_finetune) and (epoch % 1000 == 0) and (acc_current < 0.2) and (model_type not in ('lin', 'linear')):
                self.clf = deepcopy(self._init_net_template).apply(_full_weight_reset).to(self.device)
                optimizer = optim.Adam(self.clf.parameters(), lr=lr_eff, weight_decay=0)

            # Garantisce almeno min_ep epoche in warm-start per integrare il nuovo batch
            if epoch < min_ep:
                if max_ep > 0 and epoch >= max_ep:
                    break
                continue

            if acc_current >= 0.99:
                break
            if patience > 0 and attempts >= patience and acc_current >= 0.85:
                break
            if attempts >= 50 and model_type in ('lin', 'linear'):
                break
            if max_ep > 0 and epoch >= max_ep:
                break

        return epoch, float(acc_current), float(loss_current)

    def predict_logits_tensor(self, X_tensor, Y_tensor):
        """Inferenza veloce su tensori già normalizzati (restituisce logits su CPU)."""
        ds = FastEvalTensorDataset(X_tensor, torch.as_tensor(Y_tensor).long())
        loader_te = DataLoader(ds, shuffle=False, **self.args['loader_te_args'])
        self.clf.eval()
        logits = torch.zeros([len(Y_tensor), self.n_classes])
        with torch.no_grad():
            for x, _, idxs in loader_te:
                x = x.to(self.device)
                out, _ = self.clf(x)
                logits[idxs] = out.detach().cpu()
        return logits

    def get_embedding(self, X, Y, return_probs=False, precomputed_tensor=None):
        if precomputed_tensor is not None:
            ds = FastEvalTensorDataset(precomputed_tensor, torch.as_tensor(Y).long())
        else:
            ds = self.handler(X, Y, transform=self.args['transformTest'])
        loader_te = DataLoader(ds, shuffle=False, **self.args['loader_te_args'])
        self.clf.eval()
        embedding = torch.zeros([len(Y), self.clf.get_embedding_dim()])
        probs = torch.zeros([len(Y), self.n_classes]) if return_probs else None
        with torch.no_grad():
            for x, _, idxs in loader_te:
                x = x.to(self.device)
                out, e1 = self.clf(x)
                embedding[idxs] = e1.detach().cpu()
                if return_probs:
                    probs[idxs] = F.softmax(out, dim=1).detach().cpu()
        if return_probs:
            return embedding, probs
        return embedding

    def query(self, n):
        idxs_unlabeled = np.arange(self.n_pool)[~self.idxs_lb]
        y_np = self.Y.numpy() if isinstance(self.Y, torch.Tensor) else np.asarray(self.Y)

        x_eval_sub = self.X_eval_tensor[idxs_unlabeled] if self.X_eval_tensor is not None else None
        embs_t, probs_t = self.get_embedding(
            self.X[idxs_unlabeled] if x_eval_sub is None else None,
            y_np[idxs_unlabeled],
            return_probs=True,
            precomputed_tensor=x_eval_sub,
        )

        embs = embs_t.numpy().astype(np.float64)
        raw_probs = probs_t.numpy().astype(np.float64)
        m = len(idxs_unlabeled)
        n = min(n, m)

        pred_labels = np.argmax(raw_probs, axis=-1)
        res_probs = -1.0 * raw_probs.copy()
        res_probs[np.arange(m), pred_labels] += 1.0

        emb_norms_sq = np.sum(embs ** 2, axis=-1)
        prob_norms_sq = np.sum(res_probs ** 2, axis=-1)
        grad_norms = np.sqrt(np.maximum(prob_norms_sq * emb_norms_sq, 0.0))

        # Seeding k-means++ euclideo (BADGE standard)
        chosen = set()
        chosen_list = []
        min_dist = None

        for step in range(n):
            if step == 0:
                ind = int(np.argmax(prob_norms_sq * emb_norms_sq))
                min_dist = _euclidean_distance(res_probs, prob_norms_sq, embs, emb_norms_sq, ind)
                min_dist[ind] = 0.0
            else:
                d2 = min_dist ** 2
                d2[chosen_list] = 0.0
                s_d2 = float(np.sum(d2))
                if s_d2 > 0.0:
                    ind = int(np.random.choice(m, p=d2 / s_d2))
                else:
                    avail = [i for i in range(m) if i not in chosen]
                    ind = int(np.random.choice(avail))

                new_d = _euclidean_distance(res_probs, prob_norms_sq, embs, emb_norms_sq, ind)
                min_dist = np.minimum(min_dist, new_d)
                min_dist[chosen_list] = 0.0
                min_dist[ind] = 0.0

            chosen.add(ind)
            chosen_list.append(ind)

        # Statistiche interne sul batch scelto da BADGE
        sel = np.asarray(chosen_list, dtype=int)
        k = len(sel)
        conf = np.max(raw_probs, axis=-1)
        ent = -np.sum(raw_probs * np.log(np.clip(raw_probs, 1e-12, 1.0)), axis=-1)
        true_y_sel = y_np[idxs_unlabeled[sel]]
        pred_y_sel = pred_labels[sel]

        counts = np.bincount(true_y_sel, minlength=self.n_classes)
        p_cls = counts[counts > 0] / float(k)
        class_balance = float(-np.sum(p_cls * np.log(p_cls)) / np.log(self.n_classes)) if self.n_classes > 1 else 1.0

        p_norms = np.sqrt(np.maximum(prob_norms_sq, 0.0))
        z_norms = np.sqrt(np.maximum(emb_norms_sq, 0.0))
        p_hat = np.divide(res_probs, p_norms[:, None], out=np.zeros_like(res_probs), where=p_norms[:, None] > 1e-12)
        z_hat = np.divide(embs, z_norms[:, None], out=np.zeros_like(embs), where=z_norms[:, None] > 1e-12)
        p_sel, z_sel = p_hat[sel], z_hat[sel]

        if k <= 1:
            mean_cos_dist = 0.0
            max_nb_cos_sim = 0.0
        elif k <= 2500:
            cos_mat = np.clip((p_sel @ p_sel.T) * (z_sel @ z_sel.T), -1.0, 1.0)
            mean_cos_dist = float(1.0 - (np.sum(cos_mat) - np.trace(cos_mat)) / (k * (k - 1)))
            np.fill_diagonal(cos_mat, -np.inf)
            max_nb_cos_sim = float(np.mean(np.max(cos_mat, axis=1)))
        else:
            cross = p_sel.T @ z_sel
            sum_all = float(np.sum(cross ** 2))
            diag_sum = float(np.sum(np.sum(p_sel ** 2, axis=1) * np.sum(z_sel ** 2, axis=1)))
            mean_cos_dist = float(1.0 - (sum_all - diag_sum) / (k * (k - 1)))
            max_nb_cos_sim = np.nan

        gn_sel = float(np.mean(grad_norms[sel]))
        gn_pool = float(np.mean(grad_norms))
        self.last_query_stats = {
            'grad_norm_sel_mean': gn_sel,
            'grad_norm_pool_mean': gn_pool,
            'uncertainty_gain_ratio': float(gn_sel / max(gn_pool, 1e-12)),
            'conf_sel_mean': float(np.mean(conf[sel])),
            'conf_pool_mean': float(np.mean(conf)),
            'entropy_sel_mean': float(np.mean(ent[sel])),
            'entropy_pool_mean': float(np.mean(ent)),
            'query_error_rate': float(np.mean(pred_y_sel != true_y_sel)),
            'mean_pairwise_cosine_dist': mean_cos_dist,
            'max_neighbor_cosine_sim': max_nb_cos_sim,
            'batch_unique_classes': int(np.sum(counts > 0)),
            'batch_class_balance': class_balance,
            'kmeanspp_d2_sum': float(np.sum(min_dist ** 2)) if min_dist is not None else 0.0,
        }
        return idxs_unlabeled[chosen_list]
