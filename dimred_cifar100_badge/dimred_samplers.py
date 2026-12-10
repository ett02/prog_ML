"""
Implementazione standalone e non invasiva di BADGE con riduzione dimensionale
del gradient embedding g_x in R^{K * d} per dataset con molte classi (es. CIFAR-100, K=100):

1. ExactBadgeSampler:
   Baseline esatta in R^{K * d} (k-means++ euclideo con fattorizzazione Zhang et al. O(m*(K+d))).
2. TopMBadgeSampler(top_m):
   Troncamento strutturale / sparso ai soli blocchi delle top-m classi piu' probabili
   (azzera le restanti K - m coordinate del residuo di probabilita' mantenendo gli indici
   originali di classe, evitando sovrapposizioni tra classi diverse).
3. PCABadgeSampler(proj_dim):
   Riduzione spettrale globale tramite Matrix-Free Randomized SVD (Halko-Martinsson-Tropp)
   eseguita a mini-batch su GPU senza mai allocare la matrice densa N x (K*d) da 2.56 GB,
   con calcolo esatto della varianza spiegata cumulativa.

Carica Strategy direttamente da query_strategies/strategy.py tramite importlib
senza modificare alcun file originale della repository.
"""

from copy import deepcopy
import importlib.util
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_STRAT_PATH = os.path.join(_REPO_ROOT, 'query_strategies', 'strategy.py')
_spec = importlib.util.spec_from_file_location('_orig_strategy_dimred', _STRAT_PATH)
_orig_strategy_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig_strategy_mod)
Strategy = _orig_strategy_mod.Strategy


class FastEvalTensorDataset(Dataset):
    """Dataset in memoria per inferenza/embedding rapidi su tensori gia' normalizzati."""

    def __init__(self, X_tensor, Y_tensor):
        self.X = X_tensor
        self.Y = Y_tensor

    def __getitem__(self, index):
        return self.X[index], self.Y[index], index

    def __len__(self):
        return len(self.X)


def _full_weight_reset(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.reset_parameters()
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        m.reset_running_stats()
        if m.affine:
            m.reset_parameters()


def _kronecker_dist_to_center(res_probs, prob_norms_sq, embs, emb_norms_sq, idx_c):
    cp_vec = res_probs[idx_c]
    cp_sq = prob_norms_sq[idx_c]
    cz_vec = embs[idx_c]
    cz_sq = emb_norms_sq[idx_c]
    dist_sq = prob_norms_sq * emb_norms_sq + cp_sq * cz_sq - 2.0 * (res_probs @ cp_vec) * (embs @ cz_vec)
    return np.sqrt(np.clip(dist_sq, a_min=0.0, a_max=None))


def _kmeanspp_kronecker(res_probs, prob_norms_sq, embs, emb_norms_sq, n):
    """Seeding k-means++ euclideo in O(m*(K+d)) sui fattori del prodotto di Kronecker."""
    m = len(res_probs)
    n = min(n, m)
    chosen = set()
    chosen_list = []
    min_dist = None

    for step in range(n):
        if step == 0:
            ind = int(np.argmax(prob_norms_sq * emb_norms_sq))
            min_dist = _kronecker_dist_to_center(res_probs, prob_norms_sq, embs, emb_norms_sq, ind)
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

            new_d = _kronecker_dist_to_center(res_probs, prob_norms_sq, embs, emb_norms_sq, ind)
            min_dist = np.minimum(min_dist, new_d)
            min_dist[chosen_list] = 0.0
            min_dist[ind] = 0.0

        chosen.add(ind)
        chosen_list.append(ind)

    pot_sum = float(np.sum(min_dist ** 2)) if min_dist is not None else 0.0
    return chosen_list, pot_sum


def _kmeanspp_dense(Phi, n):
    """Seeding k-means++ euclideo su matrice proiettata densa Phi in R^{m x p}."""
    Phi64 = np.asarray(Phi, dtype=np.float64)
    m = Phi64.shape[0]
    n = min(n, m)
    norms_sq = np.sum(Phi64 ** 2, axis=1)

    chosen = set()
    chosen_list = []
    min_dist_sq = None

    for step in range(n):
        if step == 0:
            ind = int(np.argmax(norms_sq))
            dist_sq = np.clip(norms_sq + norms_sq[ind] - 2.0 * (Phi64 @ Phi64[ind]), a_min=0.0, a_max=None)
            min_dist_sq = dist_sq
            min_dist_sq[ind] = 0.0
        else:
            d2 = min_dist_sq.copy()
            d2[chosen_list] = 0.0
            s_d2 = float(np.sum(d2))
            if s_d2 > 0.0:
                ind = int(np.random.choice(m, p=d2 / s_d2))
            else:
                avail = [i for i in range(m) if i not in chosen]
                ind = int(np.random.choice(avail))

            new_d2 = np.clip(norms_sq + norms_sq[ind] - 2.0 * (Phi64 @ Phi64[ind]), a_min=0.0, a_max=None)
            min_dist_sq = np.minimum(min_dist_sq, new_d2)
            min_dist_sq[chosen_list] = 0.0
            min_dist_sq[ind] = 0.0

        chosen.add(ind)
        chosen_list.append(ind)

    pot_sum = float(np.sum(min_dist_sq)) if min_dist_sq is not None else 0.0
    return chosen_list, pot_sum


def _matrix_free_randomized_pca(res_probs_np, embs_np, proj_dim, device, oversampling=20, n_power_iter=1, batch_size=512):
    """
    Calcola la proiezione PCA dei gradient embeddings G_i = res_probs_i \\otimes embs_i
    (in R^{K*d}) senza mai allocare la matrice densa m x (K*d), usando Randomized SVD
    (Halko-Martinsson-Tropp) a mini-batch su GPU/CPU.

    Restituisce:
      - Phi_proj: ndarray (m, p) float64 — proiezione ortogonale G @ V_p^T sul sottospazio principale
      - evr_cum: float — frazione di varianza totale spiegata dalle prime p componenti
      - spectrum_evr: ndarray (r,) float64 — varianza spiegata da ciascuna delle prime r componenti
    """
    m, k_cls = res_probs_np.shape
    d_emb = embs_np.shape[1]
    full_dim = k_cls * d_emb
    p = min(int(proj_dim), m, full_dim)
    r = min(p + int(oversampling), m, full_dim)

    with torch.no_grad():
        P_t = torch.as_tensor(res_probs_np, dtype=torch.float32, device=device)
        Z_t = torch.as_tensor(embs_np, dtype=torch.float32, device=device)

        # Media esatta mu = (1/m) sum_i p_i z_i^T in R^{K x d}
        mu = (P_t.T @ Z_t) / float(m)

        # Varianza totale esatta ||G - 1 mu^T||_F^2 = sum_i ||p_i||^2 ||z_i||^2 - m ||mu||_F^2
        total_sq_norm = float(torch.sum(torch.sum(P_t ** 2, dim=1) * torch.sum(Z_t ** 2, dim=1)).item())
        mean_sq_norm = float(m * torch.sum(mu ** 2).item())
        total_var = max(total_sq_norm - mean_sq_norm, 1e-12)

        def _right_mul_centered(Omega_kdr):
            """Calcola Y = (G - 1 mu^T) @ Omega in R^{m x r} a mini-batch."""
            r_cur = Omega_kdr.shape[2]
            Omega_flat = Omega_kdr.reshape(k_cls, d_emb * r_cur)
            mu_shift = torch.einsum('kd,kdr->r', mu, Omega_kdr)
            Y_out = torch.empty((m, r_cur), dtype=torch.float32, device=device)
            for s in range(0, m, batch_size):
                e = min(s + batch_size, m)
                Pb = P_t[s:e]
                Zb = Z_t[s:e]
                # (b, K) @ (K, d*r) -> (b, d, r), poi contrazione su d -> (b, r)
                T = (Pb @ Omega_flat).view(e - s, d_emb, r_cur)
                Y_out[s:e] = torch.einsum('bd,bdr->br', Zb, T) - mu_shift
            return Y_out

        def _left_mul_centered(Q_mr):
            """Calcola B = Q^T @ (G - 1 mu^T) in R^{r x K x d} a mini-batch."""
            r_cur = Q_mr.shape[1]
            B_out = torch.zeros((r_cur, k_cls, d_emb), dtype=torch.float32, device=device)
            q_sum = torch.sum(Q_mr, dim=0)
            for s in range(0, m, batch_size):
                e = min(s + batch_size, m)
                Qb = Q_mr[s:e]
                Pb = P_t[s:e]
                Zb = Z_t[s:e]
                # (b, r, K) -> (r*K, b) @ (b, d) -> (r, K, d)
                QP = (Qb.unsqueeze(2) * Pb.unsqueeze(1)).reshape(e - s, r_cur * k_cls)
                B_out += (QP.T @ Zb).view(r_cur, k_cls, d_emb)
            B_out -= q_sum[:, None, None] * mu.unsqueeze(0)
            return B_out

        # 1. Range finder iniziale + power iterations
        Omega = torch.randn((k_cls, d_emb, r), dtype=torch.float32, device=device)
        Y = _right_mul_centered(Omega)
        Q, _ = torch.linalg.qr(Y, mode='reduced')
        B = _left_mul_centered(Q)

        for _ in range(int(n_power_iter)):
            Y = _right_mul_centered(B.permute(1, 2, 0).contiguous())
            Q, _ = torch.linalg.qr(Y, mode='reduced')
            B = _left_mul_centered(Q)

        # 2. SVD della matrice piccola B in R^{r x (K*d)}
        B_flat = B.reshape(r, full_dim)
        U_tilde, S, Vh = torch.linalg.svd(B_flat, full_matrices=False)

        # Coordinate centrate nel sottospazio principale + ripristino media proiettata
        # (preserva esattamente le distanze euclidee e mantiene il significato della norma dall'origine)
        U_p = U_tilde[:, :p]
        S_p = S[:p]
        Vh_p = Vh[:p, :]
        Phi_centered = (Q @ U_p) * S_p.unsqueeze(0)
        mu_proj = mu.reshape(1, full_dim) @ Vh_p.T
        Phi_proj = (Phi_centered + mu_proj).cpu().numpy().astype(np.float64)

        s_sq = (S.cpu().numpy().astype(np.float64)) ** 2
        spectrum_evr = s_sq / total_var
        evr_cum = float(np.clip(np.sum(spectrum_evr[:p]), 0.0, 1.0))

    return Phi_proj, evr_cum, spectrum_evr


def _distance_fidelity_metrics(exact_factors, approx_mode, approx_data, n_pairs=2000, seed=42):
    """
    Misura quanto fedelmente la rappresentazione ridotta preserva le distanze euclidee
    esatte nello spazio completo R^{K*d} su n_pairs coppie casuali.
    """
    res_p = exact_factors['res_probs']
    p_sq = exact_factors['prob_norms_sq']
    embs = exact_factors['embs']
    z_sq = exact_factors['emb_norms_sq']
    m = len(res_p)

    if approx_mode == 'exact' or m < 2:
        return 1.0, 0.0

    rng = np.random.RandomState(seed)
    ia = rng.randint(0, m, size=n_pairs)
    ib = rng.randint(0, m, size=n_pairs)
    same = (ia == ib)
    ib[same] = (ib[same] + 1) % m

    dot_p = np.sum(res_p[ia] * res_p[ib], axis=1)
    dot_z = np.sum(embs[ia] * embs[ib], axis=1)
    d_exact = np.sqrt(np.clip(p_sq[ia] * z_sq[ia] + p_sq[ib] * z_sq[ib] - 2.0 * dot_p * dot_z, 0.0, None))

    if approx_mode == 'top_m':
        rp_m, psq_m = approx_data
        dot_pm = np.sum(rp_m[ia] * rp_m[ib], axis=1)
        d_approx = np.sqrt(np.clip(psq_m[ia] * z_sq[ia] + psq_m[ib] * z_sq[ib] - 2.0 * dot_pm * dot_z, 0.0, None))
    elif approx_mode == 'dense':
        Phi = approx_data
        d_approx = np.linalg.norm(Phi[ia] - Phi[ib], axis=1)
    else:
        raise ValueError(f"approx_mode non supportato: {approx_mode}")

    valid = d_exact > 1e-8
    if not np.any(valid):
        return 1.0, 0.0
    corr = float(spearmanr(d_exact[valid], d_approx[valid]).statistic)
    if np.isnan(corr):
        corr = 0.0
    rel_err = float(np.mean(np.abs(d_approx[valid] - d_exact[valid]) / d_exact[valid]))
    return corr, rel_err


class Cifar100BadgeBase(Strategy):
    """Classe base strumentata per esperimenti di riduzione dimensionale su BADGE (K=100 o K=10)."""

    def __init__(self, X_train, Y, idxs_lb, net, train_handler, args, X_eval_tensor=None, train_mode='cold'):
        super().__init__(X_train, Y, idxs_lb, net, train_handler, args)
        if train_mode not in ('cold', 'warm'):
            raise ValueError(f"train_mode deve essere 'cold' o 'warm', ricevuto {train_mode}")
        self.train_mode = train_mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_classes = int(len(np.unique(self.Y.numpy() if isinstance(self.Y, torch.Tensor) else self.Y)))
        self._init_net_template = deepcopy(net)
        self.X_eval_tensor = X_eval_tensor
        self.clf = None
        self.last_query_stats = {}
        self.last_pca_spectrum = None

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
        max_epochs=100,
        min_epochs_warm=20,
        max_epochs_warm=50,
        patience=20,
        warm_lr_factor=0.5,
        verbose=False,
    ):
        is_warm = (self.train_mode == 'warm' and round_idx > 0 and self.clf is not None)
        if not is_warm:
            self.clf = deepcopy(self._init_net_template).apply(_full_weight_reset).to(self.device)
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

        while True:
            epoch += 1
            acc_current, loss_current = self._train_one_epoch(loader_tr, optimizer)
            if acc_current > best_acc + 1e-4:
                best_acc = acc_current
                attempts = 0
            else:
                attempts += 1

            if verbose:
                print(f"ep={epoch} att={attempts} tr_acc={acc_current:.4f}", flush=True)

            if epoch < min_ep:
                if max_ep > 0 and epoch >= max_ep:
                    break
                continue

            if acc_current >= 0.99:
                break
            if patience > 0 and attempts >= patience and acc_current >= 0.75:
                break
            if max_ep > 0 and epoch >= max_ep:
                break

        return epoch, float(acc_current), float(loss_current)

    def predict_logits_tensor(self, X_tensor, Y_tensor):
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

    def _extract_factors(self):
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

        return {
            'idxs_unlabeled': idxs_unlabeled,
            'embs': embs,
            'raw_probs': raw_probs,
            'pred_labels': pred_labels,
            'res_probs': res_probs,
            'emb_norms_sq': emb_norms_sq,
            'prob_norms_sq': prob_norms_sq,
            'grad_norms': grad_norms,
        }

    def _finalize_stats(
        self,
        factors,
        chosen_list,
        embed_time_s,
        proj_time_s,
        kmeans_time_s,
        dist_corr,
        dist_rel_err,
        pca_evr=np.nan,
        effective_dim=0,
        pot_sum=0.0,
    ):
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
        p_cls = counts[counts > 0] / float(k)
        class_balance = float(-np.sum(p_cls * np.log(p_cls)) / np.log(self.n_classes)) if self.n_classes > 1 else 1.0

        gn_sel = float(np.mean(grad_norms[sel]))
        gn_pool = float(np.mean(grad_norms))
        self.last_query_stats = {
            'effective_dim': int(effective_dim),
            'embed_time_s': round(float(embed_time_s), 4),
            'proj_time_s': round(float(proj_time_s), 4),
            'kmeans_time_s': round(float(kmeans_time_s), 4),
            'dist_corr_spearman': float(dist_corr),
            'dist_rel_error': float(dist_rel_err),
            'pca_explained_var_ratio': float(pca_evr) if not np.isnan(pca_evr) else np.nan,
            'grad_norm_sel_mean': gn_sel,
            'grad_norm_pool_mean': gn_pool,
            'uncertainty_gain_ratio': float(gn_sel / max(gn_pool, 1e-12)),
            'conf_sel_mean': float(np.mean(conf[sel])),
            'entropy_sel_mean': float(np.mean(ent[sel])),
            'query_error_rate': float(np.mean(pred_y_sel != true_y_sel)),
            'batch_unique_classes': int(np.sum(counts > 0)),
            'batch_class_coverage_pct': float(100.0 * np.sum(counts > 0) / float(self.n_classes)),
            'batch_class_balance': class_balance,
            'potential_sum': float(pot_sum),
        }


class ExactBadgeSampler(Cifar100BadgeBase):
    """BADGE Esatto nello spazio completo R^{K * d} (fattorizzazione Zhang et al.)."""

    def query(self, n):
        t0 = time.time()
        factors = self._extract_factors()
        t_emb = time.time() - t0

        t_km0 = time.time()
        chosen_list, pot_sum = _kmeanspp_kronecker(
            factors['res_probs'], factors['prob_norms_sq'],
            factors['embs'], factors['emb_norms_sq'], n,
        )
        t_km = time.time() - t_km0

        full_dim = self.n_classes * factors['embs'].shape[1]
        self._finalize_stats(
            factors, chosen_list,
            embed_time_s=t_emb, proj_time_s=0.0, kmeans_time_s=t_km,
            dist_corr=1.0, dist_rel_err=0.0, pca_evr=1.0,
            effective_dim=full_dim, pot_sum=pot_sum,
        )
        return factors['idxs_unlabeled'][chosen_list]


class TopMBadgeSampler(Cifar100BadgeBase):
    """
    Troncamento di g_x ai soli blocchi delle top-m classi piu' probabili per ciascun punto.
    Mantiene le posizioni originali delle classi (sparsificazione di res_probs) preservando
    l'ortogonalita' tra esempi con insiemi top-m disgiunti.
    """

    def __init__(self, X_train, Y, idxs_lb, net, train_handler, args, top_m=5, X_eval_tensor=None, train_mode='cold'):
        super().__init__(X_train, Y, idxs_lb, net, train_handler, args, X_eval_tensor=X_eval_tensor, train_mode=train_mode)
        if top_m < 1:
            raise ValueError(f"top_m deve essere >= 1, ricevuto {top_m}")
        self.top_m = min(int(top_m), self.n_classes)

    def query(self, n):
        t0 = time.time()
        factors = self._extract_factors()
        t_emb = time.time() - t0

        tp0 = time.time()
        raw_probs = factors['raw_probs']
        res_probs_full = factors['res_probs']
        m_pts = len(raw_probs)

        if self.top_m >= self.n_classes:
            res_probs_m = res_probs_full
        else:
            # Seleziona in O(m*K) gli indici delle top-m classi piu' probabili per riga
            top_idx = np.argpartition(raw_probs, -self.top_m, axis=1)[:, -self.top_m:]
            res_probs_m = np.zeros_like(res_probs_full)
            row_idx = np.arange(m_pts)[:, None]
            res_probs_m[row_idx, top_idx] = res_probs_full[row_idx, top_idx]

        prob_norms_sq_m = np.sum(res_probs_m ** 2, axis=-1)
        t_proj = time.time() - tp0

        t_km0 = time.time()
        chosen_list, pot_sum = _kmeanspp_kronecker(
            res_probs_m, prob_norms_sq_m,
            factors['embs'], factors['emb_norms_sq'], n,
        )
        t_km = time.time() - t_km0

        dist_corr, dist_rel_err = _distance_fidelity_metrics(
            factors, 'top_m', (res_probs_m, prob_norms_sq_m), seed=42 + int(self.idxs_lb.sum()),
        )
        eff_dim = self.top_m * factors['embs'].shape[1]
        self._finalize_stats(
            factors, chosen_list,
            embed_time_s=t_emb, proj_time_s=t_proj, kmeans_time_s=t_km,
            dist_corr=dist_corr, dist_rel_err=dist_rel_err, pca_evr=np.nan,
            effective_dim=eff_dim, pot_sum=pot_sum,
        )
        return factors['idxs_unlabeled'][chosen_list]


class PCABadgeSampler(Cifar100BadgeBase):
    """
    Riduzione dimensionale tramite Matrix-Free Randomized PCA (su GPU) dei gradient embeddings
    g_x in R^{K*d} -> R^{proj_dim}, seguita da k-means++ nello spazio proiettato.
    """

    def __init__(
        self, X_train, Y, idxs_lb, net, train_handler, args,
        proj_dim=256, oversampling=20, n_power_iter=1,
        X_eval_tensor=None, train_mode='cold',
    ):
        super().__init__(X_train, Y, idxs_lb, net, train_handler, args, X_eval_tensor=X_eval_tensor, train_mode=train_mode)
        self.proj_dim = int(proj_dim)
        self.oversampling = int(oversampling)
        self.n_power_iter = int(n_power_iter)

    def query(self, n):
        t0 = time.time()
        factors = self._extract_factors()
        t_emb = time.time() - t0

        tp0 = time.time()
        Phi_pca, evr_cum, spectrum_evr = _matrix_free_randomized_pca(
            factors['res_probs'], factors['embs'],
            proj_dim=self.proj_dim, device=self.device,
            oversampling=self.oversampling, n_power_iter=self.n_power_iter,
        )
        self.last_pca_spectrum = spectrum_evr
        t_proj = time.time() - tp0

        t_km0 = time.time()
        chosen_list, pot_sum = _kmeanspp_dense(Phi_pca, n)
        t_km = time.time() - t_km0

        dist_corr, dist_rel_err = _distance_fidelity_metrics(
            factors, 'dense', Phi_pca, seed=42 + int(self.idxs_lb.sum()),
        )
        self._finalize_stats(
            factors, chosen_list,
            embed_time_s=t_emb, proj_time_s=t_proj, kmeans_time_s=t_km,
            dist_corr=dist_corr, dist_rel_err=dist_rel_err, pca_evr=evr_cum,
            effective_dim=Phi_pca.shape[1], pot_sum=pot_sum,
        )
        return factors['idxs_unlabeled'][chosen_list]


def run_scalability_benchmark(
    n_unlabeled=48000,
    n_classes=100,
    emb_dim=128,
    n_query=2000,
    top_m_list=(1, 5, 10),
    pca_dims=(64, 256),
    naive_sample_steps=20,
    seed=123,
):
    """
    Micro-benchmark controllato di tempi (s) e memoria stimata (MB) su un singolo round CIFAR-100:
    confronta BADGE Naive Esplicito (ICLR 2020, matrice densa m x 12800), BADGE Esatto Fattorizzato
    (Zhang et al., 2023), Top-m (m=1,5,10) e PCA Matrix-Free (p=64,256).
    """
    rng = np.random.RandomState(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Genera probabilita' realistiche (softmax piccata) ed embedding ReLU non negativi
    logits = rng.randn(n_unlabeled, n_classes).astype(np.float32) * 2.5
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    embs = np.maximum(rng.randn(n_unlabeled, emb_dim).astype(np.float32), 0.0)

    pred = np.argmax(probs, axis=1)
    res_p = -probs.astype(np.float64)
    res_p[np.arange(n_unlabeled), pred] += 1.0
    embs64 = embs.astype(np.float64)
    p_sq = np.sum(res_p ** 2, axis=1)
    z_sq = np.sum(embs64 ** 2, axis=1)

    factors = {
        'res_probs': res_p, 'prob_norms_sq': p_sq,
        'embs': embs64, 'emb_norms_sq': z_sq,
    }
    full_dim = n_classes * emb_dim
    rows = []

    # 1. BADGE Naive Esplicito (ICLR 2020): allocazione matrice m x (K*d) in float32 + estrapolazione esatta k-means++
    t0 = time.time()
    G_naive = np.empty((n_unlabeled, full_dim), dtype=np.float32)
    for c in range(n_classes):
        G_naive[:, c * emb_dim:(c + 1) * emb_dim] = embs * res_p[:, c:c + 1].astype(np.float32)
    t_build_naive = time.time() - t0
    naive_ram_mb = G_naive.nbytes / (1024.0 ** 2)

    t1 = time.time()
    norms_naive = np.sum(G_naive ** 2, axis=1)
    min_d2 = norms_naive + norms_naive[0] - 2.0 * (G_naive @ G_naive[0])
    steps_run = min(int(naive_sample_steps), n_query)
    for st in range(1, steps_run):
        d2 = np.clip(norms_naive + norms_naive[st] - 2.0 * (G_naive @ G_naive[st]), 0.0, None)
        min_d2 = np.minimum(min_d2, d2)
    t_steps = time.time() - t1
    t_km_naive_est = t_steps * (float(n_query) / float(steps_run))
    del G_naive, norms_naive, min_d2

    rows.append({
        'method': 'BADGE_Naive_2020',
        'effective_dim': full_dim,
        'ram_embedding_mb': round(naive_ram_mb, 2),
        'prep_or_proj_time_s': round(t_build_naive, 3),
        'kmeans_time_s': round(t_km_naive_est, 3),
        'total_query_time_s': round(t_build_naive + t_km_naive_est, 3),
        'dist_corr_spearman': 1.0,
        'dist_rel_error': 0.0,
        'note': f'estrapolato da {steps_run} passi reali su matrice densa float32',
    })

    # 2. BADGE Esatto Fattorizzato (Zhang et al. 2023)
    t_km0 = time.time()
    _kmeanspp_kronecker(res_p, p_sq, embs64, z_sq, n_query)
    t_km_exact = time.time() - t_km0
    factored_ram_mb = (res_p.nbytes + embs64.nbytes) / (1024.0 ** 2)
    rows.append({
        'method': 'BADGE_Exact',
        'effective_dim': full_dim,
        'ram_embedding_mb': round(factored_ram_mb, 2),
        'prep_or_proj_time_s': 0.0,
        'kmeans_time_s': round(t_km_exact, 3),
        'total_query_time_s': round(t_km_exact, 3),
        'dist_corr_spearman': 1.0,
        'dist_rel_error': 0.0,
        'note': 'fattorizzazione esatta Kronecker O(m*(K+d))',
    })

    # 3. Top-m
    for tm in top_m_list:
        tp0 = time.time()
        top_idx = np.argpartition(probs, -tm, axis=1)[:, -tm:]
        rp_m = np.zeros_like(res_p)
        row_idx = np.arange(n_unlabeled)[:, None]
        rp_m[row_idx, top_idx] = res_p[row_idx, top_idx]
        psq_m = np.sum(rp_m ** 2, axis=1)
        t_p = time.time() - tp0

        tk0 = time.time()
        _kmeanspp_kronecker(rp_m, psq_m, embs64, z_sq, n_query)
        t_k = time.time() - tk0
        corr, rerr = _distance_fidelity_metrics(factors, 'top_m', (rp_m, psq_m), seed=seed)
        rows.append({
            'method': f'BADGE_Top{tm}',
            'effective_dim': tm * emb_dim,
            'ram_embedding_mb': round((rp_m.nbytes + embs64.nbytes) / (1024.0 ** 2), 2),
            'prep_or_proj_time_s': round(t_p, 3),
            'kmeans_time_s': round(t_k, 3),
            'total_query_time_s': round(t_p + t_k, 3),
            'dist_corr_spearman': round(corr, 4),
            'dist_rel_error': round(rerr, 4),
            'note': f'blocchi top-{tm} classi sparsificati',
        })

    # 4. PCA Matrix-Free
    for pdim in pca_dims:
        tp0 = time.time()
        Phi_pca, evr_cum, _ = _matrix_free_randomized_pca(res_p, embs64, proj_dim=pdim, device=device)
        t_p = time.time() - tp0

        tk0 = time.time()
        _kmeanspp_dense(Phi_pca, n_query)
        t_k = time.time() - tk0
        corr, rerr = _distance_fidelity_metrics(factors, 'dense', Phi_pca, seed=seed)
        rows.append({
            'method': f'BADGE_PCA_{pdim}',
            'effective_dim': pdim,
            'ram_embedding_mb': round(Phi_pca.nbytes / (1024.0 ** 2), 2),
            'prep_or_proj_time_s': round(t_p, 3),
            'kmeans_time_s': round(t_k, 3),
            'total_query_time_s': round(t_p + t_k, 3),
            'dist_corr_spearman': round(corr, 4),
            'dist_rel_error': round(rerr, 4),
            'note': f'Matrix-Free RandSVD (var spiegata={100*evr_cum:.1f}%)',
        })

    return rows
