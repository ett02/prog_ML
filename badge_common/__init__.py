"""
Pacchetto comune leggero condiviso tra le tre cartelle sperimentali
(cosine_badge, warmstart_aug_badge, dimred_cifar100_badge) senza modificare
alcun file originale della repository BADGE.

Gli import sono mantenuti espliciti per sotto-modulo (base_strategy, kmeans_pp,
data_models, analysis_utils) cosi' gli script analyze_*.py non caricano PyTorch.
"""
