"""
Motori k-means++ unificati e ottimizzati per BADGE:
- kmeanspp_kronecker: seeding euclideo esatto in O(m*(K+d)) sui fattori Kronecker
  (lavora direttamente su min_dist_sq evitando sqrt(), **2, copie e fancy indexing ridondanti).
- kmeanspp_dense: seeding euclideo su rappresentazioni dense proiettate Phi in R^{m x p}.
- kmeanspp_cosine: seeding Weighted Cosine BADGE con peso
      w_alpha(x) = min_{c in S} (1 - cos(g_x, c)) * ||g_x||_2^alpha.
"""

import numpy as np


def kmeanspp_kronecker(res_probs, prob_norms_sq, embs, emb_norms_sq, n):
    """Seeding k-means++ euclideo in O(m*(K+d)) sui fattori del prodotto di Kronecker."""
    m = len(res_probs)
    n = min(int(n), m)
    if n <= 0:
        return [], 0.0

    g_norms_sq = prob_norms_sq * emb_norms_sq
    chosen_mask = np.zeros(m, dtype=bool)
    chosen_list = []
    min_dist_sq = None

    for step in range(n):
        if step == 0:
            ind = int(np.argmax(g_norms_sq))
            dist_sq = g_norms_sq + g_norms_sq[ind] - 2.0 * (res_probs @ res_probs[ind]) * (embs @ embs[ind])
            min_dist_sq = np.clip(dist_sq, a_min=0.0, a_max=None)
            min_dist_sq[ind] = 0.0
        else:
            s_d2 = float(np.sum(min_dist_sq))
            if s_d2 > 0.0:
                ind = int(np.random.choice(m, p=min_dist_sq / s_d2))
            else:
                avail = np.flatnonzero(~chosen_mask)
                ind = int(np.random.choice(avail))

            new_d2 = g_norms_sq + g_norms_sq[ind] - 2.0 * (res_probs @ res_probs[ind]) * (embs @ embs[ind])
            np.clip(new_d2, a_min=0.0, a_max=None, out=new_d2)
            np.minimum(min_dist_sq, new_d2, out=min_dist_sq)
            min_dist_sq[ind] = 0.0

        chosen_mask[ind] = True
        chosen_list.append(ind)

    pot_sum = float(np.sum(min_dist_sq)) if min_dist_sq is not None else 0.0
    return chosen_list, pot_sum


def kmeanspp_dense(Phi, n):
    """Seeding k-means++ euclideo su matrice proiettata densa Phi in R^{m x p}."""
    Phi64 = np.asarray(Phi, dtype=np.float64)
    m = Phi64.shape[0]
    n = min(int(n), m)
    if n <= 0:
        return [], 0.0

    norms_sq = np.sum(Phi64 ** 2, axis=1)
    chosen_mask = np.zeros(m, dtype=bool)
    chosen_list = []
    min_dist_sq = None

    for step in range(n):
        if step == 0:
            ind = int(np.argmax(norms_sq))
            dist_sq = norms_sq + norms_sq[ind] - 2.0 * (Phi64 @ Phi64[ind])
            min_dist_sq = np.clip(dist_sq, a_min=0.0, a_max=None)
            min_dist_sq[ind] = 0.0
        else:
            s_d2 = float(np.sum(min_dist_sq))
            if s_d2 > 0.0:
                ind = int(np.random.choice(m, p=min_dist_sq / s_d2))
            else:
                avail = np.flatnonzero(~chosen_mask)
                ind = int(np.random.choice(avail))

            new_d2 = norms_sq + norms_sq[ind] - 2.0 * (Phi64 @ Phi64[ind])
            np.clip(new_d2, a_min=0.0, a_max=None, out=new_d2)
            np.minimum(min_dist_sq, new_d2, out=min_dist_sq)
            min_dist_sq[ind] = 0.0

        chosen_mask[ind] = True
        chosen_list.append(ind)

    pot_sum = float(np.sum(min_dist_sq)) if min_dist_sq is not None else 0.0
    return chosen_list, pot_sum


def kmeanspp_cosine(p_hat, z_hat, grad_norms, n, alpha=2.0, first_center='prob'):
    """
    Seeding Weighted Cosine BADGE (alpha-BADGE) in O(m*(K+d)):
        w_alpha(x) = min_{c in S} (1 - cos(g_x, c)) * ||g_x||_2^alpha
    """
    m = len(grad_norms)
    n = min(int(n), m)
    if n <= 0:
        return [], 0.0

    alpha = float(alpha)
    valid_mask = grad_norms > 1e-12
    max_norm = float(np.max(grad_norms)) if np.any(valid_mask) else 1.0

    # Normalizzazione per max_norm previene overflow/underflow per qualsiasi alpha >= 0
    if alpha == 0.0:
        u_weights = np.where(valid_mask, 1.0, 0.0)
    else:
        scaled_norms = np.where(valid_mask, grad_norms / max_norm, 0.0)
        u_weights = scaled_norms ** alpha

    chosen_mask = np.zeros(m, dtype=bool)
    chosen_list = []
    min_cos_dist = None

    for step in range(n):
        if step == 0:
            if first_center == 'argmax' and alpha > 0.0 and np.any(valid_mask):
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
            w_sum = float(np.sum(weights))

            if w_sum > 0.0:
                ind = int(np.random.choice(m, p=weights / w_sum))
            else:
                # Fallback: solo distanza angolare sui punti rimanenti, altrimenti uniforme
                ang_sum = float(np.sum(min_cos_dist))
                if ang_sum > 0.0:
                    ind = int(np.random.choice(m, p=min_cos_dist / ang_sum))
                else:
                    avail = np.flatnonzero(~chosen_mask)
                    ind = int(np.random.choice(avail))

            new_cos_dist = 1.0 - (p_hat @ p_hat[ind]) * (z_hat @ z_hat[ind])
            np.clip(new_cos_dist, 0.0, 2.0, out=new_cos_dist)
            np.minimum(min_cos_dist, new_cos_dist, out=min_cos_dist)
            min_cos_dist[ind] = 0.0

        chosen_mask[ind] = True
        chosen_list.append(ind)

    pot_sum = float(np.sum(min_cos_dist * u_weights)) if min_cos_dist is not None else 0.0
    return chosen_list, pot_sum
