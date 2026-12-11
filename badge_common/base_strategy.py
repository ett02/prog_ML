"""
Classe base unificata per tutte le varianti sperimentali di BADGE.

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
from torch.utils.data import DataLoader

from .data_models import FastTensorDataset

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_STRATEGY_CLS = None


def load_original_strategy_class():
    """Carica e memorizza in cache Strategy da query_strategies/strategy.py."""
    global _STRATEGY_CLS
    if _STRATEGY_CLS is None:
        strat_path = os.path.join(_REPO_ROOT, 'query_strategies', 'strategy.py')
        spec = importlib.util.spec_from_file_location('_orig_strategy_shared', strat_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _STRATEGY_CLS = mod.Strategy
    return _STRATEGY_CLS


Strategy = load_original_strategy_class()


def full_weight_reset(m):
    """Reset completo di Conv2d, Linear e BatchNorm1d/2d/3d (pesi + running_mean/var)."""
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.reset_parameters()
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        m.reset_running_stats()
        if m.affine:
            m.reset_parameters()


class UnifiedBadgeBase(Strategy):
    """
    Sottoclasse non invasiva e unificata di Strategy condivisa tra gli esperimenti:
    - supporta automaticamente GPU con fallback CPU;
    - gestisce sia train_mode='cold' (reset completo con BatchNorm) sia 'warm' (fine-tuning);
    - accelera inferenza ed estrazione embedding tramite X_eval_tensor pre-normalizzati;
    - funziona con qualsiasi architettura (mlp, lin, resnet, vgg, K=10 o K=100);
    - calcola in modo uniforme le metriche interne e geometriche sul batch selezionato.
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
        max_epochs=120,
        min_epochs_warm=20,
        max_epochs_warm=60,
        patience=25,
        patience_min_acc=0.85,
        warm_lr_factor=0.5,
        verbose=False,
    ):
        """
        Addestra il modello al round corrente secondo self.train_mode ('cold' o 'warm').
        Restituisce: (epochs_run, final_train_acc, final_train_loss).
        """
        is_warm = (self.train_mode == 'warm' and round_idx > 0 and self.clf is not None)
        if not is_warm:
            self.clf = deepcopy(self._init_net_template).apply(full_weight_reset).to(self.device)
            lr_eff = float(self.args['lr'])
            min_ep = 1
            max_ep = int(max_epochs)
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
                mode_lbl = 'WARM' if is_warm else 'COLD'
                print(f"[{mode_lbl}] ep={epoch} att={attempts} tr_acc={acc_current:.4f} tr_loss={loss_current:.4f}", flush=True)

            if epoch < min_ep:
                if max_ep > 0 and epoch >= max_ep:
                    break
                continue

            if acc_current >= 0.99:
                break
            if patience > 0 and attempts >= patience and acc_current >= patience_min_acc:
                break
            if attempts >= 50 and model_type in ('lin', 'linear'):
                break
            if max_ep > 0 and epoch >= max_ep:
                break

        return epoch, float(acc_current), float(loss_current)

    def predict_logits_tensor(self, X_tensor, Y_tensor):
        """Inferenza veloce su tensori gia' normalizzati (restituisce logits su CPU)."""
        ds = FastTensorDataset(X_tensor, torch.as_tensor(Y_tensor).long())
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
            ds = FastTensorDataset(precomputed_tensor, torch.as_tensor(Y).long())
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

    def _extract_unlabeled_factors(self, compute_unit_dirs=False):
        """
        Estrae per tutti i punti non etichettati i fattori del gradient embedding
        g_x = res_probs[x] \\otimes embs[x] senza allocare la matrice m x (K*d).
        Calcola p_hat/z_hat sull'intero pool solo se compute_unit_dirs=True.
        """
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

        pred_labels = np.argmax(raw_probs, axis=-1)
        res_probs = -1.0 * raw_probs.copy()
        res_probs[np.arange(m), pred_labels] += 1.0

        emb_norms_sq = np.sum(embs ** 2, axis=-1)
        prob_norms_sq = np.sum(res_probs ** 2, axis=-1)
        grad_norms = np.sqrt(np.maximum(prob_norms_sq * emb_norms_sq, 0.0))

        factors = {
            'idxs_unlabeled': idxs_unlabeled,
            'embs': embs,
            'raw_probs': raw_probs,
            'pred_labels': pred_labels,
            'res_probs': res_probs,
            'emb_norms_sq': emb_norms_sq,
            'prob_norms_sq': prob_norms_sq,
            'grad_norms': grad_norms,
        }

        if compute_unit_dirs:
            p_norms = np.sqrt(np.maximum(prob_norms_sq, 0.0))
            z_norms = np.sqrt(np.maximum(emb_norms_sq, 0.0))
            factors['p_hat'] = np.divide(res_probs, p_norms[:, None], out=np.zeros_like(res_probs), where=p_norms[:, None] > 1e-12)
            factors['z_hat'] = np.divide(embs, z_norms[:, None], out=np.zeros_like(embs), where=z_norms[:, None] > 1e-12)

        return factors

    def _compute_batch_stats(
        self,
        factors,
        chosen_list,
        include_angular=True,
        include_collinear_09=True,
        include_pool_uncertainty=True,
        include_coverage_pct=False,
        potential_key='potential_sum',
        potential_val=0.0,
        extra_stats=None,
    ):
        """Calcola in modo uniforme le metriche interne, di classe e geometriche sul batch scelto."""
        sel = np.asarray(chosen_list, dtype=int)
        k = len(sel)

        idxs_unlabeled = factors['idxs_unlabeled']
        raw_probs = factors['raw_probs']
        pred_labels = factors['pred_labels']
        grad_norms = factors['grad_norms']

        conf = np.max(raw_probs, axis=-1)
        ent = -np.sum(raw_probs * np.log(np.clip(raw_probs, 1e-12, 1.0)), axis=-1)

        y_np = self.Y.numpy() if isinstance(self.Y, torch.Tensor) else np.asarray(self.Y)
        true_y_sel = y_np[idxs_unlabeled[sel]]
        pred_y_sel = pred_labels[sel]

        counts = np.bincount(true_y_sel, minlength=self.n_classes)
        n_unique_cls = int(np.sum(counts > 0))
        p_cls = counts[counts > 0] / float(max(k, 1))
        class_balance = float(-np.sum(p_cls * np.log(p_cls)) / np.log(self.n_classes)) if self.n_classes > 1 else 1.0

        gn_sel = float(np.mean(grad_norms[sel]))
        gn_pool = float(np.mean(grad_norms))

        stats = {}
        if extra_stats:
            stats.update(extra_stats)

        stats.update({
            'grad_norm_sel_mean': gn_sel,
            'grad_norm_pool_mean': gn_pool,
            'uncertainty_gain_ratio': float(gn_sel / max(gn_pool, 1e-12)),
            'conf_sel_mean': float(np.mean(conf[sel])),
            'entropy_sel_mean': float(np.mean(ent[sel])),
            'query_error_rate': float(np.mean(pred_y_sel != true_y_sel)),
            'batch_unique_classes': n_unique_cls,
            'batch_class_balance': class_balance,
            potential_key: float(potential_val),
        })

        if include_pool_uncertainty:
            stats['conf_pool_mean'] = float(np.mean(conf))
            stats['entropy_pool_mean'] = float(np.mean(ent))

        if include_coverage_pct:
            stats['batch_class_coverage_pct'] = float(100.0 * n_unique_cls / float(self.n_classes))

        if include_angular:
            # Normalizza solo i k punti scelti se p_hat/z_hat non sono gia' presenti sul pool
            if 'p_hat' in factors and 'z_hat' in factors:
                p_sel = factors['p_hat'][sel]
                z_sel = factors['z_hat'][sel]
            else:
                rp_sel = factors['res_probs'][sel]
                em_sel = factors['embs'][sel]
                pn_sel = np.sqrt(np.maximum(factors['prob_norms_sq'][sel], 0.0))
                zn_sel = np.sqrt(np.maximum(factors['emb_norms_sq'][sel], 0.0))
                p_sel = np.divide(rp_sel, pn_sel[:, None], out=np.zeros_like(rp_sel), where=pn_sel[:, None] > 1e-12)
                z_sel = np.divide(em_sel, zn_sel[:, None], out=np.zeros_like(em_sel), where=zn_sel[:, None] > 1e-12)

            if k <= 1:
                mean_cos_dist = 0.0
                max_nb_cos_sim = 0.0
                frac_collinear_09 = 0.0
            elif k <= 2500:
                cos_mat = np.clip((p_sel @ p_sel.T) * (z_sel @ z_sel.T), -1.0, 1.0)
                sum_off_diag = float(np.sum(cos_mat) - np.trace(cos_mat))
                mean_cos_dist = float(1.0 - sum_off_diag / (k * (k - 1)))
                np.fill_diagonal(cos_mat, -np.inf)
                max_sims = np.max(cos_mat, axis=1)
                max_nb_cos_sim = float(np.mean(max_sims))
                frac_collinear_09 = float(np.mean(max_sims > 0.9))
            else:
                cross = p_sel.T @ z_sel
                sum_all = float(np.sum(cross ** 2))
                diag_sum = float(np.sum(np.sum(p_sel ** 2, axis=1) * np.sum(z_sel ** 2, axis=1)))
                mean_cos_dist = float(1.0 - (sum_all - diag_sum) / (k * (k - 1)))
                max_sims = np.full(k, -np.inf, dtype=np.float64)
                chunk = 512
                for start in range(0, k, chunk):
                    end = min(start + chunk, k)
                    sub = np.clip((p_sel[start:end] @ p_sel.T) * (z_sel[start:end] @ z_sel.T), -1.0, 1.0)
                    for r_i in range(end - start):
                        sub[r_i, start + r_i] = -np.inf
                    max_sims[start:end] = np.max(sub, axis=1)
                max_nb_cos_sim = float(np.mean(max_sims))
                frac_collinear_09 = float(np.mean(max_sims > 0.9))

            stats['mean_pairwise_cosine_dist'] = mean_cos_dist
            stats['max_neighbor_cosine_sim'] = max_nb_cos_sim
            if include_collinear_09:
                stats['frac_collinear_gt09'] = frac_collinear_09

        self.last_query_stats = stats
        return stats
