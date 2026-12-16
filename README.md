# Structure is Supervision: Multiview Masked Autoencoders for Radiology

This repository contains the code for the paper "*Structure is Supervision: Multiview Masked Autoencoders
for Radiology*" published at the Transactions on Machine Learning Research (TMLR) Journal.

**Abstract**: Building robust medical machine learning systems requires pretraining strategies that exploit the intrinsic structure present in clinical data. We introduce Multiview Masked Autoencoder (MVMAE), a self-supervised framework that leverages the natural multi-view organization of radiology studies to learn view-invariant and disease-relevant representations. MVMAE combines masked image reconstruction with cross-view alignment, transforming clinical redundancy across projections into a powerful self-supervisory signal. We further extend this approach with MVMAE-V2T, which incorporates radiology reports as an auxiliary text-based learning signal to enhance semantic grounding while preserving fully vision-based inference. Evaluated on a downstream disease classification task on three large-scale public datasets, MIMIC-CXR, CheXpert, and PadChest, MVMAE consistently outperforms supervised and vision–language baselines. Furthermore, MVMAE-V2T provides additional gains, particularly in low-label regimes where structured textual supervision is most beneficial. Together, these results establish the importance of structural and textual supervision as complementary paths toward scalable, clinically grounded medical foundation models.

---

This repository provides the official implementation of **Multiview Masked Autoencoder (MVMAE)** and **MVMAE-V2T**, as well as the experimental baselines discussed in the paper. All datasets can be downloaded from publicly available sources (see relevant information in the paper). The harmonization map proposed and used to acquire the labels in the Padchest dataset is stored in the  ``/utils`` directory as ``padchest_to_mimic_mapping.csv``.


## Instructions

## 1) MVMAE Pretraining

Run MVMAE pretraining with the reconstruction+alignment losses:

```bash
python main_mm_mae.py
```

![MVMAE Pretraining](figures/MVMAE.png)

---

## 2) MVMAE‑V2T (Vision‑to‑Text) Pretraining

```bash
python main_mm_mae.py --config-name=config_v2t
```

This variant augments MVMAE with a **V2T head** to learn from the paired radiology reports, adding a Vision‑to‑Text loss to the total objective.

![MVMAE‑V2T Pretraining](figures/MVMAE-V2T.png)

---

## 3) Offline Evaluation

Evaluate (Full finetuning or Linear Probing) pretrained encoders with an ensemble classifier to produce study‑level predictions:

```bash
python main_mm_mae.py ++offline_eval.do_offline_eval=True ++training.do_pretraining=False
```

![Offline Evaluation](figures/OFFLINE_EVAL.png)

## Clarifications:
Note on PadChest label mapping: If a source label appears multiple times in utils/padchest_to_mimic_mapping.csv, use its last occurrence to reproduce the mapping used in our experiments.

## Citing
To cite this work please use the following BibTEX entry:

```
@article{laguna2025structure,
  title={Structure is Supervision: Multiview Masked Autoencoders for Radiology},
  author={Laguna, Sonia and Agostini, Andrea and Ryser, Alain and Ruiperez-Campillo, Samuel and Cannistraci, Irene and Vandenhirtz, Moritz and Mandt, Stephan and Deperrois, Nicolas and Nooralahzadeh, Farhad and Krauthammer, Michael and others},
  journal={Transactions on Machine Learning Research (TMLR)},
  year={2026}
}
```
