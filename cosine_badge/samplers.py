"""
Implementazione standalone e non invasiva di:
1. EuclideanBadgeInstrumented: BADGE originale (distanza euclidea in k-means++),
   matematicamente identico a query_strategies/badge_sampling.py ma strumentato
   con metriche geometriche intra-batch (norma, coseno, collinearita', classi).
2. CosineBadgeSampling: variante Weighted Cosine BADGE (alpha-BADGE) che separa
   diversita' direzionale e intensita' dell'incertezza campionando con peso:
       w_alpha(x) = min_{c in S} (1 - cos(g_x, c)) * ||g_x||_2^alpha
   sfruttando la fattorizzazione di Kronecker O(m*(C+d)) senza allocare C*d.
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from badge_common.base_strategy import UnifiedBadgeBase
from badge_common.kmeans_pp import kmeanspp_cosine, kmeanspp_kronecker


class EuclideanBadgeInstrumented(UnifiedBadgeBase):
    """
    BADGE Base originale (k-means++ con distanza euclidea al quadrato sui gradient embeddings).
    Algoritmo di selezione identico a query_strategies/badge_sampling.py.
    """

    def query(self, n):
        factors = self._extract_unlabeled_factors(compute_unit_dirs=False)
        chosen_list, pot_sum = kmeanspp_kronecker(
            factors['res_probs'],
            factors['prob_norms_sq'],
            factors['embs'],
            factors['emb_norms_sq'],
            n,
        )
        self._compute_batch_stats(
            factors,
            chosen_list,
            include_angular=True,
            include_collinear_09=True,
            include_pool_uncertainty=True,
            potential_key='potential_sum',
            potential_val=pot_sum,
        )
        return factors['idxs_unlabeled'][chosen_list]


class CosineBadgeSampling(UnifiedBadgeBase):
    """
    Variante Weighted Cosine BADGE (alpha-BADGE).
    Separa esplicitamente diversita' angolare e incertezza campionando con peso:
        w_alpha(x) = min_{c in S} (1 - cos(g_x, c)) * ||g_x||_2^alpha

    Parametri aggiuntivi:
    - alpha (float >= 0): esponente sulla norma del gradiente ||g_x||_2.
    - first_center ('prob' | 'argmax'): scelta del primo centro.
    """

    def __init__(
        self, X, Y, idxs_lb, net, handler, args,
        alpha=2.0, first_center='prob', X_eval_tensor=None, train_mode='cold',
    ):
        super().__init__(X, Y, idxs_lb, net, handler, args, X_eval_tensor=X_eval_tensor, train_mode=train_mode)
        if alpha < 0:
            raise ValueError(f"alpha deve essere >= 0, ricevuto {alpha}")
        if first_center not in ('prob', 'argmax'):
            raise ValueError(f"first_center deve essere 'prob' o 'argmax', ricevuto {first_center}")
        self.alpha = float(alpha)
        self.first_center = first_center

    def query(self, n):
        factors = self._extract_unlabeled_factors(compute_unit_dirs=True)
        chosen_list, pot_sum = kmeanspp_cosine(
            factors['p_hat'],
            factors['z_hat'],
            factors['grad_norms'],
            n,
            alpha=self.alpha,
            first_center=self.first_center,
        )
        self._compute_batch_stats(
            factors,
            chosen_list,
            include_angular=True,
            include_collinear_09=True,
            include_pool_uncertainty=True,
            potential_key='potential_sum',
            potential_val=pot_sum,
        )
        return factors['idxs_unlabeled'][chosen_list]
