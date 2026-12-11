"""
Modulo standalone e non invasivo per studiare l'effetto di:
- Cold-Starting (riaddestramento da zero a ogni round) vs Warm-Starting (fine-tuning
  riutilizzando i pesi e i buffer di BatchNorm del round precedente);
- Disattivazione vs Attivazione della Data Augmentation standard;
esclusivamente sull'algoritmo BADGE.
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from badge_common.base_strategy import UnifiedBadgeBase
from badge_common.kmeans_pp import kmeanspp_kronecker


class WarmColdBadgeSampling(UnifiedBadgeBase):
    """
    Implementazione strumentata di BADGE (k-means++ euclideo fattorizzato Zhang et al.)
    con gestione esplicita del regime di addestramento ('cold' vs 'warm').
    """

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
        return super().train_round(
            round_idx=round_idx,
            max_epochs=max_epochs_cold,
            min_epochs_warm=min_epochs_warm,
            max_epochs_warm=max_epochs_warm,
            patience=patience,
            patience_min_acc=0.85,
            warm_lr_factor=warm_lr_factor,
            verbose=verbose,
        )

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
            include_collinear_09=False,
            include_pool_uncertainty=True,
            potential_key='kmeanspp_d2_sum',
            potential_val=pot_sum,
        )
        return factors['idxs_unlabeled'][chosen_list]
