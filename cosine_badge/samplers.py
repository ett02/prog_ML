"""
Implementazione standalone e non invasiva di:
1. EuclideanBadgeInstrumented: BADGE originale (distanza euclidea in k-means++),
   matematicamente identico a query_strategies/badge_sampling.py ma strumentato
   con metriche geometriche intra-batch (norma, coseno, collinearità, classi).
2. CosineBadgeSampling: variante Weighted Cosine BADGE (alpha-BADGE) che separa
   diversità direzionale e intensità dell'incertezza campionando con peso:
       w_alpha(x) = min_{c in S} (1 - cos(g_x, c)) * ||g_x||_2^alpha
   sfruttando la fattorizzazione di Kronecker O(m*(C+d)) senza allocare C*d.

Carica Strategy direttamente da query_strategies/strategy.py tramite importlib
per non modificare alcun file originale ed evitare gli import legacy (torchfile)
presenti in query_strategies/__init__.py.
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_STRAT_PATH = os.path.join(_REPO_ROOT, 'query_strategies', 'strategy.py')
_spec = importlib.util.spec_from_file_location('_orig_strategy_module', _STRAT_PATH)
_orig_strategy_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig_strategy_mod)
Strategy = _orig_strategy_mod.Strategy


class BadgeMetricsBase(Strategy):
    """
    Sottoclasse non invasiva di Strategy che:
    - supporta automaticamente GPU (CUDA/ROCm) con fallback CPU;
    - corregge get_embedding(..., return_probs=True) per funzionare con qualsiasi
      architettura (mlp, resnet, vgg, lin) senza dipendere da self.clf.linear;
    - restituisce il numero di epoche effettuate da train();
    - calcola in modo uniforme tutte le metriche interne e geometriche sul batch
      selezionato sia per BADGE Euclideo sia per Cosine-BADGE.
    """

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_classes = int(len(np.unique(self.Y.numpy() if isinstance(self.Y, torch.Tensor) else self.Y)))
        self.last_query_stats = {}

    def _train(self, epoch, loader_tr, optimizer):
        self.clf.train()
        acc_final = 0.0
        loss_val = 0.0
        for _, (x, y, _) in enumerate(loader_tr):
            x = x.to(self.device)
            y = y.to(self.device)
            optimizer.zero_grad()
            out, _ = self.clf(x)
            loss = F.cross_entropy(out, y)
            acc_final += torch.sum((torch.max(out, 1)[1] == y).float()).item()
            loss.backward()
            for p in filter(lambda p: p.grad is not None, self.clf.parameters()):
                p.grad.data.clamp_(min=-0.1, max=0.1)
            optimizer.step()
            loss_val = loss.item()
        return acc_final / len(loader_tr.dataset.X), loss_val

    def train(self, reset=True, optimizer=0, verbose=False, data=None, net=None, max_epochs=300, patience=50):
        def weight_reset(m):
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                m.reset_parameters()

        if reset:
            self.clf = deepcopy(self.net).apply(weight_reset).to(self.device)
        if net is not None:
            self.clf = net.to(self.device)
        if isinstance(optimizer, int):
            optimizer = optim.Adam(self.clf.parameters(), lr=self.args['lr'], weight_decay=0)

        idxs_train = np.arange(self.n_pool)[self.idxs_lb]
        y_np = self.Y.numpy() if isinstance(self.Y, torch.Tensor) else np.asarray(self.Y)
        if data is not None and len(data) > 0:
            ds = self.handler(data[0], torch.as_tensor(data[1]).long(), transform=self.args['transform'])
        else:
            ds = self.handler(self.X[idxs_train], torch.as_tensor(y_np[idxs_train]).long(), transform=self.args['transform'])
        loader_tr = DataLoader(ds, shuffle=True, **self.args['loader_tr_args'])

        epoch = 1
        acc_current = 0.0
        best_acc = 0.0
        attempts = 0
        model_type = self.args.get('modelType', '')

        while acc_current < 0.99:
            acc_current, _ = self._train(epoch, loader_tr, optimizer)
            if acc_current > best_acc + 1e-4:
                best_acc = acc_current
                attempts = 0
            else:
                attempts += 1
            if verbose:
                print(f"{epoch} {attempts} training accuracy: {acc_current:.4f}", flush=True)

            if (epoch % 1000 == 0) and (acc_current < 0.2) and (model_type not in ('lin', 'linear')):
                self.clf = deepcopy(self.net).apply(weight_reset).to(self.device)
                optimizer = optim.Adam(self.clf.parameters(), lr=self.args['lr'], weight_decay=0)

            if patience > 0 and attempts >= patience and acc_current >= 0.90:
                break
            if attempts >= 50 and model_type in ('lin', 'linear'):
                break
            if max_epochs > 0 and epoch >= max_epochs:
                break
            epoch += 1

        return epoch if acc_current >= 0.99 else (epoch - 1)

    def predict_prob(self, X, Y, model=None, exp=True):
        if model is None or isinstance(model, list):
            model = self.clf
        loader_te = DataLoader(
            self.handler(X, Y, transform=self.args['transformTest']),
            shuffle=False,
            **self.args['loader_te_args'],
        )
        model.eval()
        probs = torch.zeros([len(Y), self.n_classes])
        with torch.no_grad():
            for x, _, idxs in loader_te:
                x = x.to(self.device)
                out, _ = model(x)
                if exp:
                    out = F.softmax(out, dim=1)
                probs[idxs] = out.detach().cpu()
        return probs

    def get_embedding(self, X, Y, return_probs=False):
        loader_te = DataLoader(
            self.handler(X, Y, transform=self.args['transformTest']),
            shuffle=False,
            **self.args['loader_te_args'],
        )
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

    def _extract_unlabeled_factors(self):
        """
        Estrae per tutti i punti non etichettati i fattori del gradient embedding
        g_x = res_probs[x] \\otimes embs[x] senza costruire la matrice m x (C*d).
        """
        idxs_unlabeled = np.arange(self.n_pool)[~self.idxs_lb]
        y_np = self.Y.numpy() if isinstance(self.Y, torch.Tensor) else np.asarray(self.Y)
        embs_t, probs_t = self.get_embedding(self.X[idxs_unlabeled], y_np[idxs_unlabeled], return_probs=True)

        embs = embs_t.numpy().astype(np.float64)
        raw_probs = probs_t.numpy().astype(np.float64)
        m = len(idxs_unlabeled)

        pred_labels = np.argmax(raw_probs, axis=-1)
        res_probs = -1.0 * raw_probs.copy()
        res_probs[np.arange(m), pred_labels] += 1.0

        emb_norms_sq = np.sum(embs ** 2, axis=-1)
        prob_norms_sq = np.sum(res_probs ** 2, axis=-1)
        grad_norms = np.sqrt(np.maximum(prob_norms_sq * emb_norms_sq, 0.0))

        p_norms = np.sqrt(np.maximum(prob_norms_sq, 0.0))
        z_norms = np.sqrt(np.maximum(emb_norms_sq, 0.0))
        p_hat = np.divide(res_probs, p_norms[:, None], out=np.zeros_like(res_probs), where=p_norms[:, None] > 1e-12)
        z_hat = np.divide(embs, z_norms[:, None], out=np.zeros_like(embs), where=z_norms[:, None] > 1e-12)

        return {
            'idxs_unlabeled': idxs_unlabeled,
            'embs': embs,
            'raw_probs': raw_probs,
            'pred_labels': pred_labels,
            'res_probs': res_probs,
            'emb_norms_sq': emb_norms_sq,
            'prob_norms_sq': prob_norms_sq,
            'grad_norms': grad_norms,
            'p_hat': p_hat,
            'z_hat': z_hat,
        }

    def _compute_batch_stats(self, factors, chosen_list, potential_sum=0.0):
        """
        Calcola tutte le metriche di incertezza, diversità direzionale coseno,
        ridondanza collineare e bilanciamento di classe sul batch selezionato.
        """
        sel = np.asarray(chosen_list, dtype=int)
        k = len(sel)

        idxs_unlabeled = factors['idxs_unlabeled']
        raw_probs = factors['raw_probs']
        pred_labels = factors['pred_labels']
        grad_norms = factors['grad_norms']
        p_hat = factors['p_hat']
        z_hat = factors['z_hat']

        conf = np.max(raw_probs, axis=-1)
        ent = -np.sum(raw_probs * np.log(np.clip(raw_probs, 1e-12, 1.0)), axis=-1)

        y_np = self.Y.numpy() if isinstance(self.Y, torch.Tensor) else np.asarray(self.Y)
        true_y_sel = y_np[idxs_unlabeled[sel]]
        pred_y_sel = pred_labels[sel]

        counts = np.bincount(true_y_sel, minlength=self.n_classes)
        p_cls = counts[counts > 0] / float(k)
        class_balance = float(-np.sum(p_cls * np.log(p_cls)) / np.log(self.n_classes)) if self.n_classes > 1 else 1.0

        # Geometria angolare intra-batch via Kronecker: cos(g_i, g_j) = <p_hat_i, p_hat_j> * <z_hat_i, z_hat_j>
        p_sel = p_hat[sel]
        z_sel = z_hat[sel]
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
            # Calcolo esatto O(K*C*d) per la media + chunking per il max vicino
            cross = p_sel.T @ z_sel
            sum_all = float(np.sum(cross ** 2))
            diag_sum = float(np.sum( np.sum(p_sel ** 2, axis=1) * np.sum(z_sel ** 2, axis=1) ))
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

        gn_sel = float(np.mean(grad_norms[sel]))
        gn_pool = float(np.mean(grad_norms))
        gain_ratio = float(gn_sel / max(gn_pool, 1e-12))

        self.last_query_stats = {
            'grad_norm_sel_mean': gn_sel,
            'grad_norm_pool_mean': gn_pool,
            'uncertainty_gain_ratio': gain_ratio,
            'conf_sel_mean': float(np.mean(conf[sel])),
            'conf_pool_mean': float(np.mean(conf)),
            'entropy_sel_mean': float(np.mean(ent[sel])),
            'entropy_pool_mean': float(np.mean(ent)),
            'query_error_rate': float(np.mean(pred_y_sel != true_y_sel)),
            'mean_pairwise_cosine_dist': mean_cos_dist,
            'max_neighbor_cosine_sim': max_nb_cos_sim,
            'frac_collinear_gt09': frac_collinear_09,
            'batch_unique_classes': int(np.sum(counts > 0)),
            'batch_class_balance': class_balance,
            'potential_sum': float(potential_sum),
        }


def _euclidean_distance(res_probs, prob_norms_sq, embs, emb_norms_sq, idx_c):
    cp_vec = res_probs[idx_c]
    cp_sq = prob_norms_sq[idx_c]
    cz_vec = embs[idx_c]
    cz_sq = emb_norms_sq[idx_c]
    dist_sq = prob_norms_sq * emb_norms_sq + cp_sq * cz_sq - 2.0 * (res_probs @ cp_vec) * (embs @ cz_vec)
    return np.sqrt(np.clip(dist_sq, a_min=0.0, a_max=None))


class EuclideanBadgeInstrumented(BadgeMetricsBase):
    """
    BADGE Base originale (k-means++ con distanza euclidea al quadrato sui gradient embeddings).
    Algoritmo di selezione identico a query_strategies/badge_sampling.py.
    """

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)

    def query(self, n):
        factors = self._extract_unlabeled_factors()
        idxs_unlabeled = factors['idxs_unlabeled']
        res_probs = factors['res_probs']
        prob_norms_sq = factors['prob_norms_sq']
        embs = factors['embs']
        emb_norms_sq = factors['emb_norms_sq']
        m = len(idxs_unlabeled)
        n = min(n, m)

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
                    probs_draw = d2 / s_d2
                    ind = int(np.random.choice(m, p=probs_draw))
                else:
                    avail = [i for i in range(m) if i not in chosen]
                    ind = int(np.random.choice(avail))

                new_d = _euclidean_distance(res_probs, prob_norms_sq, embs, emb_norms_sq, ind)
                min_dist = np.minimum(min_dist, new_d)
                min_dist[chosen_list] = 0.0
                min_dist[ind] = 0.0

            chosen.add(ind)
            chosen_list.append(ind)

        pot_sum = float(np.sum(min_dist ** 2)) if min_dist is not None else 0.0
        self._compute_batch_stats(factors, chosen_list, potential_sum=pot_sum)
        return idxs_unlabeled[chosen_list]


class CosineBadgeSampling(BadgeMetricsBase):
    """
    Variante Weighted Cosine BADGE (alpha-BADGE).
    Separa esplicitamente diversità angolare e incertezza campionando con peso:
        w_alpha(x) = min_{c in S} (1 - cos(g_x, c)) * ||g_x||_2^alpha

    Parametri aggiuntivi:
    - alpha (float >= 0): esponente sulla norma del gradiente ||g_x||_2.
        * alpha = 0   -> pura diversità direzionale (spherical k-means++ sui gradienti)
        * alpha = 2   -> stessa scala quadratica ||g_x||^2 di BADGE euclideo ma senza bias di norma dei centri
        * alpha >> 2  -> regime dominato dall'incertezza (top-norm con repulsione di collinearità)
    - first_center ('prob' | 'argmax'):
        * 'prob'   -> campiona il 1° centro con P(x) \\propto ||g_x||^alpha (coerente anche per alpha=0)
        * 'argmax' -> sceglie argmax ||g_x|| per alpha > 0 (come BADGE base) e uniforme per alpha = 0
    """

    def __init__(self, X, Y, idxs_lb, net, handler, args, alpha=2.0, first_center='prob'):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        if alpha < 0:
            raise ValueError(f"alpha deve essere >= 0, ricevuto {alpha}")
        if first_center not in ('prob', 'argmax'):
            raise ValueError(f"first_center deve essere 'prob' o 'argmax', ricevuto {first_center}")
        self.alpha = float(alpha)
        self.first_center = first_center

    def query(self, n):
        factors = self._extract_unlabeled_factors()
        idxs_unlabeled = factors['idxs_unlabeled']
        grad_norms = factors['grad_norms']
        p_hat = factors['p_hat']
        z_hat = factors['z_hat']
        m = len(idxs_unlabeled)
        n = min(n, m)

        # Punti con gradiente non degenere (direzione ben definita)
        valid_mask = grad_norms > 1e-12
        max_norm = float(np.max(grad_norms)) if np.any(valid_mask) else 1.0

        # Normalizzazione per max_norm evita overflow/underflow per qualsiasi alpha >= 0
        # lasciando invariata la distribuzione di probabilità w(x) / sum(w).
        if self.alpha == 0.0:
            u_weights = np.where(valid_mask, 1.0, 0.0)
        else:
            scaled_norms = np.where(valid_mask, grad_norms / max_norm, 0.0)
            u_weights = scaled_norms ** self.alpha

        chosen = set()
        chosen_list = []
        min_cos_dist = None

        for step in range(n):
            if step == 0:
                if self.first_center == 'argmax' and self.alpha > 0.0 and np.any(valid_mask):
                    ind = int(np.argmax(grad_norms))
                else:
                    u_sum = float(np.sum(u_weights))
                    if u_sum > 0.0:
                        ind = int(np.random.choice(m, p=u_weights / u_sum))
                    else:
                        ind = int(np.random.randint(m))

                cos_sim = (p_hat @ p_hat[ind]) * (z_hat @ z_hat[ind])
                min_cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
                min_cos_dist[ind] = 0.0
            else:
                weights = min_cos_dist * u_weights
                weights[chosen_list] = 0.0
                w_sum = float(np.sum(weights))

                if w_sum > 0.0:
                    ind = int(np.random.choice(m, p=weights / w_sum))
                else:
                    # Fallback: solo distanza angolare sui punti rimanenti, altrimenti uniforme
                    ang_only = min_cos_dist.copy()
                    ang_only[chosen_list] = 0.0
                    ang_sum = float(np.sum(ang_only))
                    if ang_sum > 0.0:
                        ind = int(np.random.choice(m, p=ang_only / ang_sum))
                    else:
                        avail = [i for i in range(m) if i not in chosen]
                        ind = int(np.random.choice(avail))

                cos_sim = (p_hat @ p_hat[ind]) * (z_hat @ z_hat[ind])
                new_cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
                min_cos_dist = np.minimum(min_cos_dist, new_cos_dist)
                min_cos_dist[chosen_list] = 0.0
                min_cos_dist[ind] = 0.0

            chosen.add(ind)
            chosen_list.append(ind)

        pot_sum = float(np.sum(min_cos_dist * u_weights)) if min_cos_dist is not None else 0.0
        self._compute_batch_stats(factors, chosen_list, potential_sum=pot_sum)
        return idxs_unlabeled[chosen_list]
