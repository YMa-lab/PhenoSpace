"""
trainer.py — Single-run PhenoSpace trainer.
"""

import gc

import lightning as L
import torch
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.fabric.plugins.environments import LightningEnvironment

from .dataset import GraphDataModule
from .model import PhenoSpaceModel


class PhenoSpaceTrainer:
    """Train and evaluate a PhenoSpaceModel on one train/test split."""

    def __init__(self, args):
        self.args = args
        self.epochs = self.args.epochs

    def fit_and_evaluate(self, args, train_graphs, test_graphs) -> dict:
        """
        Train once on ``train_graphs`` and evaluate on ``test_graphs``.

        Args:
            args:         Namespace with model/training config (built by
                          ``phenospace.pipeline.run_phenospace``). ``args.out_dim``
                          must be set before calling.
            train_graphs: List of PyG ``Data`` objects for training samples.
            test_graphs:  List of PyG ``Data`` objects for test samples.

        Returns:
            dict with ``train_acc``, ``train_f1``, ``test_acc``, ``test_f1`` and
            (when ``args.latent_download`` is True) ``train_latents`` /
            ``test_latents`` keyed by file_name.
        """
        torch.manual_seed(args.init_random_state)
        torch.cuda.manual_seed(args.init_random_state)
        torch.cuda.manual_seed_all(args.init_random_state)

        args.in_dim = train_graphs[0].x.shape[1]
        print(f"Input dim: {args.in_dim} | Output dim: {args.out_dim}")
        print(f"Train samples: {len(train_graphs)} | Test samples: {len(test_graphs)}")

        data_module = GraphDataModule(
            train_graphs, test_graphs, test_graphs,
            batch_size=args.batch_size, num_workers=1,
        )

        model = PhenoSpaceModel(args.in_dim, args)

        early_stopping = EarlyStopping(
            monitor="train_patient_accuracy",
            mode="max",
            stopping_threshold=1.0,
            check_on_train_epoch_end=True,
            patience=args.extra,
            verbose=True,
        )

        trainer = L.Trainer(
            min_epochs=10,
            logger=False,
            deterministic=True,
            max_epochs=args.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            callbacks=[early_stopping],
            log_every_n_steps=1,
            num_sanity_val_steps=0,
            enable_checkpointing=False,
            plugins=[LightningEnvironment()],

        )

        gc.collect()
        torch.cuda.empty_cache()

        trainer.fit(model, data_module)
        train_acc_t = trainer.callback_metrics.get('train_patient_accuracy', None)
        train_f1_t  = trainer.callback_metrics.get('train_patient_weighted_f1', None)
        train_acc = train_acc_t.item() if train_acc_t is not None else None
        train_f1  = train_f1_t.item()  if train_f1_t  is not None else None

        test_result = trainer.test(model, data_module)
        test_acc = test_result[0].get('test_patient_accuracy', None)
        test_f1  = test_result[0].get('test_patient_weighted_f1', None)

        output = {
            'train_acc': train_acc,
            'train_f1':  train_f1,
            'test_acc':  test_acc,
            'test_f1':   test_f1,
        }

        if args.latent_download:
            model.eval()
            output['train_latents'] = model.encode_from_dataloader(data_module.train_dataloader())
            output['test_latents']  = model.encode_from_dataloader(data_module.test_dataloader())

        return output
