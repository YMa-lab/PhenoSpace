from typing import Callable, Any, Dict
import lightning as L
import torch
import torchmetrics
import logging

from torch_geometric.data import Data
from .submodules import SpotEncoder, OutputMLP
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch_scatter import scatter
import torch.nn.functional as F


class PhenoSpaceModel(L.LightningModule):
    def __init__(self, in_dim, args):
        super().__init__()
        self.in_dim = in_dim
        self.args = args
        logging.basicConfig(level=logging.INFO)
        self.logger_ = logging.getLogger("console_logger")

        self.spot_encoder = SpotEncoder(self.in_dim, latent_dim=args.zdim, hidden_dims=args.enc_dims)
        self.patient_classifier = OutputMLP(
            input_dim=args.zdim, output_dim=args.out_dim, 
            hidden_dim=args.agg_dims)
        
        self.spot_classifier = OutputMLP(
            input_dim=args.zdim, output_dim=args.out_dim,
            hidden_dim=args.spot_cls_dims)

        self.patient_loss_func = nn.CrossEntropyLoss()
        self.spot_loss_func = nn.CrossEntropyLoss()
        self.metrics = self.get_metrics()
    
    def get_metrics(self) -> Dict[str, Callable[[torch.tensor, torch.tensor], torch.tensor]]:
        metrics = dict()
        metrics['patient_accuracy'] = torchmetrics.Accuracy(task="multiclass", num_classes= self.args.out_dim)
        metrics['patient_weighted_f1'] = torchmetrics.F1Score(task="multiclass", num_classes=self.args.out_dim, average='weighted')
        return metrics
    
    def compute_loss(self, preds: torch.Tensor, gt: torch.Tensor, spot_preds: torch.Tensor, spot_gt: torch.Tensor) -> torch.Tensor:
        patient_loss = self.args.patient_cls_weight * self.patient_loss_func(preds, gt)
        spot_loss = self.args.spot_cls_weight * self.spot_loss_func(spot_preds, spot_gt)
        loss = patient_loss + spot_loss
        return patient_loss, spot_loss, loss
    
    def aggregate(self, z, batch_vector):
        graphs = []
        for i in range(batch_vector.max().item() + 1):
            graphs.append(z[batch_vector == i])
        z_padded = pad_sequence(graphs, batch_first=True)
        mask_bool = torch.zeros(z_padded.shape[:2], dtype=torch.bool, device=z.device)
        for i, node_repr in enumerate(graphs):
            mask_bool[i, :node_repr.size(0)] = 1
        
        sample_reps = scatter(z, batch_vector, dim=0, reduce='sum')
        sample_reps = F.normalize(sample_reps, p=2, dim=1)
        
        return sample_reps
    
    def entropy_filter(self, spot_pred, batch_vector):
        spot_probs = F.softmax(spot_pred, dim=1)
        entropy = -torch.sum(spot_probs * torch.log(spot_probs + 1e-10), dim=1)

        keep_mask = torch.ones_like(entropy, dtype=torch.bool)
        unique_batch_vector = batch_vector.unique()
        for b in unique_batch_vector:
            idx = (batch_vector == b).nonzero(as_tuple=True)[0]
            patient_entropy = entropy[idx]

            filter_num = int(self.args.filter_rate * len(idx))
            if filter_num > 0:
                entropy_sorted_indices = torch.argsort(patient_entropy, descending=True)
                high_entropy_spot_indices = idx[entropy_sorted_indices[:filter_num]]
                keep_mask[high_entropy_spot_indices] = False

        return keep_mask

        
    def compute_step(self, batch: Data, prefix: str, log=True) -> torch.Tensor:
        x = batch.x
        edge_index = batch.edge_index
        y_label = batch.y
        spot_label = batch.spot_label
        batch_vector = batch.batch 
        file_names = batch.file_name

        z = self.spot_encoder(x, edge_index)
        spot_preds = self.spot_classifier(z)
        keep_mask = self.entropy_filter(spot_preds, batch_vector)
        z = z[keep_mask]
        batch_vector = batch_vector[keep_mask]
       
        sample_reps = self.aggregate(z, batch_vector)
        preds = self.patient_classifier(sample_reps)  # sample x logits

        gt = y_label
        patient_loss, spot_loss, loss = self.compute_loss(preds, gt, spot_preds, spot_label)

        if log:
            self.log(f"{prefix}_patient_loss", patient_loss.item(), on_epoch=True, prog_bar=False, sync_dist=True, batch_size=len(batch_vector.unique()))
            self.log(f"{prefix}_spot_loss", spot_loss.item(), on_epoch=True, prog_bar=False, sync_dist=True, batch_size=z.shape[0])
            self.log(f"{prefix}_loss", loss.item(), on_epoch=True, prog_bar=False, sync_dist=True, batch_size=len(batch_vector.unique()))
            self._log_metric(prefix, preds, gt)

        return loss
    
    def _log_metric(self, prefix: str, logits: torch.Tensor, gt: torch.Tensor):
        for metric_name, metric_func in self.metrics.items():
            metric_str = f"{prefix}_{metric_name}"
            self.log(metric_str, metric_func(logits, gt).item(), prog_bar=False, sync_dist=True, on_step=False, on_epoch=True, batch_size=gt.shape[0])

    
    def training_step(self, batch: Data) -> torch.Tensor:
        return self.compute_step(batch, prefix='train')

    def validation_step(self, batch: Data) -> torch.Tensor:
        return self.compute_step(batch, prefix='val')

    def test_step(self, batch: Data) -> torch.Tensor:
        return self.compute_step(batch, prefix='test')

    def on_fit_start(self):
        for k, v in self.metrics.items():
            self.metrics[k] = v.to(self.device)

    def on_test_start(self):
        # fix metrics devices
        for k, v in self.metrics.items():
            self.metrics[k] = v.to(self.device)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.args.lr, weight_decay=self.args.wd)
        return optimizer
    
    # ── Inference helpers (no grad) ────────────────────────────────────────────

    @torch.no_grad()
    def encode_from_dataloader(self, dataloader) -> dict:
        """
        Run the encoder over an entire dataloader and collect per-sample outputs.

        Returns a dict keyed by file_name (str), each value being:
          {
            'spot_latent'  : np.ndarray [N, zdim]   — GNN spot embeddings
            'spot_logits'  : np.ndarray [N, n_cls]  — raw spot classifier logits
            'sample_latent': np.ndarray [zdim]      — aggregated sample embedding
          }

        These can be written directly into AnnData with utils.save_latents_to_adata().
        """
        self.eval()
        results = {}

        for batch in dataloader:
            batch = batch.to(self.device)
            x = batch.x
            edge_index = batch.edge_index
            batch_vector = batch.batch

            z = self.spot_encoder(x, edge_index)          # [N_total, zdim]
            spot_logits = self.spot_classifier(z)                  # [N_total, n_cls]
            sample_reps = self.aggregate(z, batch_vector)

            file_names = batch.file_name if isinstance(batch.file_name, list) else [batch.file_name]
            for i, fname in enumerate(file_names):
                node_mask = (batch_vector == i)
                results[fname] = {
                    'spot_latent':   z[node_mask].cpu().numpy(),
                    'spot_logits':   spot_logits[node_mask].cpu().numpy(),
                    'sample_latent': sample_reps[i].cpu().numpy(),
                }

        return results

    def on_train_epoch_end(self):
        train_acc = self.trainer.callback_metrics.get("train_patient_accuracy")
        if train_acc is not None and train_acc >= 1.0:
            print("Training accuracy reached 100%. Finishing training early and proceeding to testing.")
            self.trainer.should_stop = True  # This triggers graceful early stopping
    

