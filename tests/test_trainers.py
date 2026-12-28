"""CPU regression checks using real Lightning loops and tiny synthetic batches."""
from argparse import Namespace
from typing import NamedTuple
from unittest.mock import Mock, patch
import sys

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader

# Isolate the trainers from dataset downloads and compiled graph extensions.
with patch.dict(sys.modules, {name: Mock() for name in (
    "model.retrans", "model.autoencoder", "data_provider.md17_dm",
    "data_provider.qm9_dm", "data_provider.pcqm4mv2_dm",
)}):
    import trainer_md17 as md
    import trainer_qm9 as qm
    import trainer_pcqm4mv2 as pc


class Batch(NamedTuple):
    pos: torch.Tensor
    y: torch.Tensor
    dy: torch.Tensor
    x: object = None
    edge_index: object = None
    edge_attr: object = None


class TinyData(L.LightningDataModule):
    mean, std = 0., 1.

    def __init__(self, args):
        super().__init__()
        self.qm9 = args.dataset == 'qm9'

    def get_mean_std(self, loader):
        return self.mean, self.std

    def train_dataloader(self):
        return DataLoader(torch.ones(5, 1), batch_size=1)

    def test_dataloader(self):
        # E = x^2, F = -2x. Only the final, smaller batch has errors.
        x = torch.tensor([[1.], [2.], [3.]])
        y = torch.tensor([1., 4., 15.])
        if self.qm9:
            y = y[:, None]
        dy = torch.tensor([[-2.], [-4.], [-9.]])
        return DataLoader([Batch(x[s], y[s], dy[s]) for s in (slice(2), slice(2, 3))],
                          batch_size=None)


class TinyModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.output_model = torch.nn.Linear(1, 1, bias=False)

    def forward(self, batch, x, edge_index, edge_attr, pos):
        return self.output_model(pos.square()), None


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    trainers = []
    trainer_cls = L.Trainer

    def make_trainer(**kwargs):
        trainer = trainer_cls(enable_progress_bar=False, enable_model_summary=False, **kwargs)
        trainers.append(trainer)
        return trainer

    monkeypatch.setattr(L, "Trainer", make_trainer)

    def execute(module, **overrides):
        args = Namespace(dataset="qm9" if module is qm else "md17" if module is md else "pcqm4mv2",
                         seed=0, filename="test", dataset_arg="homo", prior_model=False,
                         node_dim=1, edge_dim=1, hidden_dim=1, n_heads=1, encoder_blocks=1,
                         decoder_blocks=1, disable_compile=True, max_epochs=1, max_steps=-1,
                         accelerator="cpu", devices=1, precision="32-true", detect_anomaly=False,
                         check_val_every_n_epoch=1, test_every_n_epochs=None, save_every_n_epochs=1,
                         test_only=True, energy_and_force=True, checkpoint_path="", batch_size=2,
                         accumulate_grad_batches=2, init_lr=0.001, weight_decay=0., scheduler="none",
                         warmup_steps=0)
        vars(args).update(overrides)
        if module is pc:
            monkeypatch.setattr(pc, "PCQM4MV2DM", TinyData)
            monkeypatch.setattr(pc, "AutoEncoder", TinyModel)
        else:
            monkeypatch.setattr(module, "MD17DM" if module is md else "QM9DM", TinyData)
            monkeypatch.setattr(module, "RelaTransEncoder", TinyModel)
            # Include a known prediction head so encoder-only loading cannot pass.
            torch.save({"state_dict": {"model.output_model.weight": torch.ones(1, 1)},
                        "pytorch-lightning_version": L.__version__}, "tiny.ckpt")
            args.checkpoint_path = overrides.get("checkpoint_path", "tiny.ckpt")
        module.main(args)
        return trainers[-1]
    return execute


def test_qm9_requires_checkpoint(run):
    with pytest.raises(ValueError, match="checkpoint_path"):
        run(qm, checkpoint_path="")


def test_qm9_full_checkpoint_and_weighted_mae(run):
    metrics = run(qm).callback_metrics
    assert metrics["test_MAE"].item() == pytest.approx(6 / 3)


def test_md17_gradients_and_weighted_mae(run):
    metrics = run(md).callback_metrics
    assert metrics["test_e_MAE"].item() == pytest.approx(6 / 3)
    assert metrics["test_f_MAE"].item() == pytest.approx(3 / 3)


@pytest.mark.parametrize("module", [md, qm])
def test_short_batch_without_checkpoint_or_inference_mode(module):
    args = Namespace(dataset="qm9" if module is qm else "md17", energy_and_force=True,
                     dataset_arg="homo", batch_size=2)
    model = TinyModel()
    torch.nn.init.ones_(model.output_model.weight)
    trainer = L.Trainer(accelerator="cpu", devices=1, inference_mode=False, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False)
    net = module.EncoderTrainer(model, args=args, mean=0., std=1.)
    metrics, = trainer.test(net, dataloaders=TinyData(args).test_dataloader())
    if module is md:
        assert metrics["test_f_MAE"] == pytest.approx(1.)
        assert metrics["test_e_MAE"] == pytest.approx(2.)
    else:
        assert metrics["test_MAE"] == pytest.approx(2.)


def test_pretraining_accumulation(run, monkeypatch):
    def step(self, batch, batch_idx):
        return self.model.output_model(batch).square().mean()

    monkeypatch.setattr(pc.AutoEncoderTrainer, "training_step", step)
    monkeypatch.setattr(pc.AutoEncoderTrainer, "test_step", lambda *args: None)
    trainer = run(pc, test_only=False)
    assert trainer.global_step == 3  # Five microbatches, including a partial pair.
