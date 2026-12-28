# [NeurIPS 2025] 3D-GSRD: 3D Molecular Graph Auto-Encoder with Selective Re-mask Decoding

Official repository for the paper "[3D-GSRD: 3D Molecular Graph Auto-Encoder with Selective Re-mask Decoding](https://arxiv.org/abs/2510.16780)".

Authors: Chang Wu*, Zhiyuan Liu*, Wen Shu, Liang Wang, Yanchen Luo, Wenqiang Lei, Yatao Bian, Junfeng Fang†, Xiang Wang†

\* Equal contribution. † Corresponding author.

## Requirements

You can create the environment for 3D-GSRD by running the following command in order:

```bash
conda create -n rep python=3.8
conda install pytorch==2.4.1 pytorch-cuda=12.1 -c pytorch -c nvidia
conda install nvidia/label/cuda-12.1.0::cuda-nvcc
pip install torch_geometric torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install lightning rdkit
conda install -c conda-forge openbabel
```

## Pretraining

```bash
bash run_pretrain.sh
```

## Finetuning for QM9

The `checkpoint_path` argument should be set to the path of the actual pretrained model checkpoint. In this script, the subtask is set to `homo`, but it can be replaced with other subtasks such as `dipole_moment`, `isotropic_polarizability`, `lumo`, `gap`, `electronic_spatial_extent`, `zpve`, `energy_U0`, `energy_U`, `enthalpy_H`, `free_energy`, `heat_capacity`. Run the following script:

```bash
bash ft_qm9.sh
```

Please note that if the `dataset_arg` is set to `energy_U0`、`energy_U`、`enthalpy_H` and `free_energy`, add `--prior_model` in the script.

To evaluate a fine-tuned QM9 model, use `--test_only --checkpoint_path /path/to/finetuned.ckpt` with the same task, split, architecture, prior and compilation settings as in fine-tuning. This restores the full Lightning checkpoint, including the prediction head.

## Finetuning for MD17

The `checkpoint_path` argument should be set to the path of the actual pretrained model checkpoint. In this script, the subtask is set to `md17_aspirin`, but it can be replaced with other subtasks such as `md17_benzene2017`, `md17_ethanol`, `md17_malonaldehyde`, `md17_naphthalene`, `md17_salicylic`, `md17_toluene`, `md17_uracil`. Run the following script:

```bash
bash ft_md17.sh
```

## Citation
If you find **3D-GSRD** useful for your research, please kindly cite using this BibTeX:
```latex
@article{wu20253d,
  title={3D-GSRD: 3D Molecular Graph Auto-Encoder with Selective Re-mask Decoding},
  author={Wu, Chang and Liu, Zhiyuan and Shu, Wen and Wang, Liang and Luo, Yanchen and Lei, Wenqiang and Bian, Yatao and Fang, Junfeng and Wang, Xiang},
  journal={arXiv preprint arXiv:2510.16780},
  year={2025}
}
```
