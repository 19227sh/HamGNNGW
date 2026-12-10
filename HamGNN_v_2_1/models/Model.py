# HamGNNGW modification notice (recorded 2026-12-10):
# This file differs from QuantumLab-ZY/HamGNN commit 89b4860e28b8bf7ea7ea08f677e5fc4987aeb394.
# H/SE training changes are described in THIRD_PARTY_NOTICES.md and
# third_party/hamgnn_file_comparison.json; original notices are retained.
"""
/*
 * @Author: Yang Zhong 
 * @Date: 2021-10-09 13:46:53 
 * @Last Modified by: Yang Zhong
 * @Last Modified time: 2021-10-29 21:09:02
 */
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional as F
import pytorch_lightning as pl
from typing import List, Dict, Union, Callable, Optional, Any

from ..utils.visualization import scatter_plot


class Model(pl.LightningModule):
    """
    A PyTorch Lightning module for scientific machine learning models.
    
    This class implements a modular architecture with representation and output components,
    handles training, validation, and testing with customizable losses and metrics, and
    supports gradient-based computations.
    
    Parameters
    ----------
    representation : nn.Module
        Neural network module that computes feature representations from input data
    output : nn.Module
        Neural network module that transforms representations into predictions
    losses : List[Dict]
        List of dictionaries defining loss functions, their targets, predictions, and weights
    validation_metrics : List[Dict]
        List of dictionaries defining metrics to track during validation
    lr : float, default=1e-3
        Initial learning rate for optimizer
    lr_decay : float, default=0.1
        Factor by which learning rate is reduced on plateau
    lr_patience : int, default=100
        Number of epochs with no improvement after which learning rate is reduced
    lr_monitor : str, default="training/total_loss"
        Metric to monitor for learning rate scheduling
    epsilon : float, default=1e-8
        Small constant for numerical stability in optimizer
    beta1 : float, default=0.99
        Exponential decay rate for first moment estimates in Adam optimizer
    beta2 : float, default=0.999
        Exponential decay rate for second moment estimates in Adam optimizer
    amsgrad : bool, default=True
        Whether to use AMSGrad variant of Adam optimizer
    max_points_to_scatter : int, default=100000
        Maximum number of points to include in scatter plots
    post_processing : callable, optional
        Function for calculating additional physical quantities that may require gradient backpropagation
    """

    def __init__(
            self,
            representation: nn.Module,
            output: nn.Module,
            losses: List[Dict],
            validation_metrics: List[Dict],
            lr: float = 1e-3,
            lr_decay: float = 0.1,
            lr_patience: int = 100,
            lr_monitor: str = "training/total_loss",
            epsilon: float = 1e-8,
            beta1: float = 0.99,
            beta2: float = 0.999,
            amsgrad: bool = True,
            max_points_to_scatter: int = 100000,
            post_processing: Optional[Callable] = None
    ):
        super().__init__()
        self.representation = representation
        self.output_module = output
        self.losses = losses
        self.metrics = validation_metrics
        
        # Optimizer parameters
        self.lr = lr
        self.lr_decay = lr_decay
        self.lr_patience = lr_patience
        self.lr_monitor = lr_monitor
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2
        self.amsgrad = amsgrad
        
        # Visualization parameters
        self.max_points_to_scatter = max_points_to_scatter
        
        # Post-processing for gradient-dependent physical quantities
        self.post_processing = post_processing
        
        # Track if derivatives are required
        self.requires_derivatives = self.output_module.derivative
        self.requires_frequency_derivatives = self._any_metric_requires(
            "requires_frequency_derivative"
        )

    def on_save_checkpoint(self, checkpoint):
        if getattr(self.output_module, "freq_basis_enabled", False):
            metadata = dict(self.output_module.freq_basis_range_metadata)
            metadata["poles"] = self.output_module.freq_basis_eps.detach().cpu().double().tolist()
            metadata["joint_real_imag"] = self.output_module.freq_basis_joint_real_imag
            metadata.update(eps_min=metadata['poles'][0], eps_max=metadata['poles'][-1],
                            num_poles=len(metadata['poles']))
            checkpoint["frequency_basis_metadata"] = metadata

    def _any_metric_requires(self, attr_name: str) -> bool:
        for metric_dict in list(self.losses) + list(self.metrics):
            metric_fn = metric_dict.get("metric")
            if getattr(metric_fn, attr_name, False):
                return True
        return False

    def _configure_metric_if_needed(self, metric_fn: Callable) -> None:
        """Attach output irrep dimensions to losses that need block metadata."""
        if not getattr(metric_fn, "requires_component_dims", False):
            return
        if getattr(metric_fn, "component_dims", None) is not None:
            return

        component_dims = getattr(self.output_module, "hamiltonian_irreps_dimensions", None)
        if component_dims is None:
            return
        if isinstance(component_dims, torch.Tensor):
            component_dims = component_dims.detach().cpu().tolist()
        metric_fn.set_component_dims(component_dims)

    @staticmethod
    def _get_target_tensor(
        batch: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
        target_key: str,
    ) -> torch.Tensor:
        if target_key in batch:
            return batch[target_key]
        if target_key in predictions:
            return predictions[target_key]
        return batch[target_key]

    @staticmethod
    def _get_batch_value(
        batch: Dict[str, torch.Tensor],
        key: str,
    ) -> Optional[Any]:
        if hasattr(batch, key):
            return getattr(batch, key)
        if isinstance(batch, dict) and key in batch:
            return batch[key]
        try:
            if key in batch:
                return batch[key]
        except Exception:
            pass
        return None

    def _infer_edge_counts(
        self,
        batch: Dict[str, torch.Tensor],
        num_graphs: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        node_batch = self._get_batch_value(batch, "batch")
        edge_index = self._get_batch_value(batch, "edge_index")
        if node_batch is None or edge_index is None:
            return None

        node_batch = torch.as_tensor(node_batch, device=device, dtype=torch.long).reshape(-1)
        edge_index = torch.as_tensor(edge_index, device=device, dtype=torch.long)
        if edge_index.numel() == 0:
            return torch.zeros(num_graphs, device=device, dtype=torch.long)

        edge_batch = node_batch[edge_index[0]]
        return torch.bincount(edge_batch, minlength=num_graphs)

    @staticmethod
    def _expand_graph_weights(
        graph_weights: torch.Tensor,
        counts: torch.Tensor,
        reference_tensor: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        expanded = torch.repeat_interleave(graph_weights, counts)
        if expanded.numel() != reference_tensor.shape[0]:
            return None
        return expanded.to(dtype=reference_tensor.dtype, device=reference_tensor.device)

    @staticmethod
    def _graph_offsets_from_counts(counts: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
        if counts is None:
            return None
        counts = torch.as_tensor(counts, device=device, dtype=torch.long).reshape(-1)
        if counts.numel() == 0:
            return counts
        return torch.cat(
            [
                torch.zeros(1, device=device, dtype=torch.long),
                torch.cumsum(counts[:-1], dim=0),
            ]
        )

    def _get_graph_counts_for_prediction(
        self,
        batch: Dict[str, torch.Tensor],
        prediction_key: str,
        reference_tensor: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        node_counts = self._get_batch_value(batch, "node_counts")
        if node_counts is not None:
            node_counts = torch.as_tensor(
                node_counts,
                device=reference_tensor.device,
                dtype=torch.long,
            ).reshape(-1)

        edge_counts = self._infer_edge_counts(
            batch,
            node_counts.numel() if node_counts is not None else 0,
            reference_tensor.device,
        )

        counts = None
        if prediction_key.startswith("onsite_"):
            counts = node_counts
        elif prediction_key.startswith("offsite_"):
            counts = edge_counts
        elif prediction_key.lower() in ["hamiltonian", "hamiltonian_real", "hamiltonian_imag", "overlap"]:
            if node_counts is not None and edge_counts is not None:
                counts = node_counts + edge_counts

        if counts is None and node_counts is not None and node_counts.sum().item() == reference_tensor.shape[0]:
            counts = node_counts
        if counts is None and edge_counts is not None and edge_counts.sum().item() == reference_tensor.shape[0]:
            counts = edge_counts
        return counts

    def _get_num_frequency_points(self, batch: Dict[str, torch.Tensor]) -> Optional[int]:
        omega_imag = self._get_batch_value(batch, "omega_imag")
        if omega_imag is None:
            return None
        omega_imag = torch.as_tensor(omega_imag)
        if omega_imag.ndim == 0:
            return None
        return int(omega_imag.shape[-1])

    def _get_graph_level_attribute(
        self,
        batch: Dict[str, torch.Tensor],
        key: str,
        reference_tensor: torch.Tensor,
        counts: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        value = self._get_batch_value(batch, key)
        if value is None:
            return None

        tensor_value = torch.as_tensor(
            value,
            device=reference_tensor.device,
            dtype=torch.long,
        ).reshape(-1)
        if tensor_value.numel() == 0:
            return None

        if counts is not None and tensor_value.numel() == reference_tensor.shape[0]:
            offsets = self._graph_offsets_from_counts(counts, reference_tensor.device)
            if offsets is not None and offsets.numel() > 0:
                tensor_value = tensor_value[offsets]

        if key == "freq_index":
            num_freq = self._get_num_frequency_points(batch)
            node_counts = self._get_batch_value(batch, "node_counts")
            if node_counts is not None:
                node_counts = torch.as_tensor(
                    node_counts,
                    device=reference_tensor.device,
                    dtype=torch.long,
                ).reshape(-1)
            if (
                num_freq is not None
                and node_counts is not None
                and node_counts.numel() == tensor_value.numel()
                and torch.any(tensor_value >= num_freq)
            ):
                collate_offsets = self._graph_offsets_from_counts(node_counts, reference_tensor.device)
                corrected = tensor_value - collate_offsets
                if not torch.any(corrected < 0) and not torch.any(corrected >= num_freq):
                    tensor_value = corrected

        return tensor_value

    def _pack_graph_tensor(
        self,
        tensor: torch.Tensor,
        counts: Optional[torch.Tensor],
    ) -> tuple:
        if counts is None or counts.numel() == 0:
            return None, None
        splits = torch.split(tensor, counts.tolist(), dim=0)
        max_rows = int(counts.max().item())
        packed_shape = (len(splits), max_rows) + tuple(tensor.shape[1:])
        packed = tensor.new_zeros(packed_shape)
        mask = torch.zeros((len(splits), max_rows), dtype=torch.bool, device=tensor.device)
        for idx, chunk in enumerate(splits):
            packed[idx, :chunk.shape[0]] = chunk
            mask[idx, :chunk.shape[0]] = True
        return packed, mask

    def _build_batch_context(
        self,
        batch: Dict[str, torch.Tensor],
        prediction_key: str,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        counts = self._get_graph_counts_for_prediction(batch, prediction_key, prediction)
        if counts is None:
            return {}

        graph_pred, graph_mask = self._pack_graph_tensor(prediction, counts)
        graph_target, _ = self._pack_graph_tensor(target, counts)
        if graph_pred is None or graph_target is None:
            return {}

        graph_freq_index = self._get_graph_level_attribute(
            batch,
            "frequency_id",
            prediction,
            counts=counts,
        )
        if graph_freq_index is None:
            graph_freq_index = self._get_graph_level_attribute(
                batch,
                "freq_index",
                prediction,
                counts=counts,
            )
        graph_structure_id = self._get_graph_level_attribute(
            batch,
            "structure_id",
            prediction,
            counts=counts,
        )
        return {
            "graph_pred": graph_pred,
            "graph_target": graph_target,
            "graph_mask": graph_mask,
            "graph_freq_index": graph_freq_index,
            "graph_structure_id": graph_structure_id,
        }

    def _evaluate_metric(
        self,
        metric_fn: Callable,
        batch: Dict[str, torch.Tensor],
        prediction_key: str,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        metric_kwargs = {}
        if getattr(metric_fn, "requires_freq_weights", False):
            metric_kwargs["sample_weights"] = self._build_frequency_sample_weights(
                batch,
                prediction_key,
                prediction,
                metric_fn,
            )
        if getattr(metric_fn, "requires_batch_context", False):
            metric_kwargs.update(
                self._build_batch_context(
                    batch,
                    prediction_key,
                    prediction,
                    target,
                )
            )
        if getattr(metric_fn, "requires_raw_batch", False):
            metric_kwargs["batch"] = batch
        if getattr(metric_fn, "requires_output_module", False):
            metric_kwargs["output_module"] = self.output_module
        if getattr(metric_fn, "requires_frequency_derivative", False):
            frequency_w = self._get_batch_value(batch, "frequency_derivative_w")
            if frequency_w is None:
                frequency_w = self._get_batch_value(batch, "w")
            metric_kwargs["frequency_derivative_input"] = frequency_w
        return metric_fn(prediction, target, **metric_kwargs)

    def _build_frequency_sample_weights(
        self,
        batch: Dict[str, torch.Tensor],
        prediction_key: str,
        reference_tensor: torch.Tensor,
        metric_fn: Callable,
    ) -> Optional[torch.Tensor]:
        frequency_weights = getattr(metric_fn, "frequency_weights", None)
        if frequency_weights is None:
            return None

        freq_index = self._get_batch_value(batch, "frequency_id")
        if freq_index is None:
            freq_index = self._get_batch_value(batch, "freq_index")
        if freq_index is None:
            return None

        freq_index = torch.as_tensor(
            freq_index,
            device=reference_tensor.device,
            dtype=torch.long,
        ).reshape(-1)
        if freq_index.numel() == 0:
            return None

        frequency_weights = frequency_weights.to(device=reference_tensor.device)
        node_counts = self._get_batch_value(batch, "node_counts")
        if torch.any(freq_index < 0) or torch.any(freq_index >= frequency_weights.numel()):
            if node_counts is not None:
                node_counts = torch.as_tensor(
                    node_counts,
                    device=reference_tensor.device,
                    dtype=torch.long,
                ).reshape(-1)
                if node_counts.numel() == freq_index.numel():
                    collate_offsets = torch.cat(
                        [
                            torch.zeros(1, device=reference_tensor.device, dtype=torch.long),
                            torch.cumsum(node_counts[:-1], dim=0),
                        ]
                    )
                    corrected_freq_index = freq_index - collate_offsets
                    if (
                        not torch.any(corrected_freq_index < 0)
                        and not torch.any(corrected_freq_index >= frequency_weights.numel())
                    ):
                        freq_index = corrected_freq_index

        if torch.any(freq_index < 0) or torch.any(freq_index >= frequency_weights.numel()):
            raise ValueError(
                "Batch freq_index contains a value outside the configured frequency_weights range."
            )

        graph_weights = frequency_weights[freq_index]
        if graph_weights.numel() == reference_tensor.shape[0]:
            return graph_weights.to(dtype=reference_tensor.dtype)

        counts = self._get_graph_counts_for_prediction(batch, prediction_key, reference_tensor)
        if counts is None:
            return None
        return self._expand_graph_weights(graph_weights, counts, reference_tensor)

    def calculate_loss(self, batch: Dict[str, torch.Tensor], 
                       predictions: Dict[str, torch.Tensor], 
                       mode: str) -> torch.Tensor:
        """
        Calculate the total loss by summing weighted individual loss components.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('training', 'validation', or 'test')
            
        Returns
        -------
        torch.Tensor
            Total weighted loss
        """
        total_loss = torch.tensor(0.0, device=self.device)
        
        for loss_dict in self.losses:
            loss_fn = loss_dict["metric"]
            self._configure_metric_if_needed(loss_fn)
            
            if "target" in loss_dict:
                prediction = predictions[loss_dict["prediction"]]
                target = self._get_target_tensor(batch, predictions, loss_dict["target"])
                component_loss = self._evaluate_metric(
                    loss_fn,
                    batch,
                    loss_dict["prediction"],
                    prediction,
                    target,
                )
                
                # Apply sparsity correction if available and applicable
                if ('sparsity_ratio' in predictions and 
                    loss_dict["prediction"].lower() in ['hamiltonian', 'hamiltonian_real', 'hamiltonian_imag']):
                    sparsity_ratio = predictions['sparsity_ratio']
                    component_loss = component_loss * sparsity_ratio
            else:
                component_loss = loss_fn(predictions[loss_dict["prediction"]])
                
            # Weight and add the loss component
            total_loss += loss_dict["loss_weight"] * component_loss
            
            # Log the individual loss component
            loss_name = getattr(loss_fn, "name", type(loss_fn).__name__.split(".")[-1])
            if getattr(self.output_module, 'freq_basis_joint_real_imag', False):
                # Keep sparsity-corrected loss components distinct from raw AO metrics.
                loss_name = 'loss_' + loss_name
            self.log(
                f"{mode}/{loss_name}_{loss_dict['prediction']}",
                component_loss,
                on_step=False,
                on_epoch=True,
            )
            
        return total_loss

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Perform a single training step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing training data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        torch.Tensor
            Training loss for this step
        """
        self._enable_position_gradients(batch)
        predictions = self(batch)
        loss = self.calculate_loss(batch, predictions, 'training')
        self.log("training/total_loss", loss, on_step=True, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single validation step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing validation data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions and targets for logging
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(
            self.requires_derivatives or self.requires_frequency_derivatives
        )
        
        self._enable_position_gradients(batch)
        predictions = self(batch)
        
        val_loss = self.calculate_loss(batch, predictions, 'validation')
        self.log("validation/total_loss", val_loss, on_step=False, on_epoch=True, prog_bar=False)
        self.log_metrics(batch, predictions, 'validation')
        
        # Collect outputs for epoch-end processing
        outputs_pred, outputs_target = {}, {}
        for loss_dict in self.losses:
            if "target" in loss_dict:
                outputs_pred[loss_dict["prediction"]] = predictions[loss_dict["prediction"]].detach().cpu().numpy()  
                target = self._get_target_tensor(batch, predictions, loss_dict["target"])
                outputs_target[loss_dict["target"]] = target.detach().cpu().numpy()
                
        return {'pred': outputs_pred, 'target': outputs_target}

    def validation_epoch_end(self, validation_step_outputs: List[Dict]) -> None:
        """
        Process and log validation results at the end of an epoch.
        
        Parameters
        ----------
        validation_step_outputs : List[Dict]
            List of outputs from all validation steps in the epoch
        """
        self._plot_prediction_vs_target(validation_step_outputs, mode='validation')

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single test step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing test data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions, targets, and processed values
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(
            self.requires_derivatives or self.requires_frequency_derivatives
        )
        
        self._enable_position_gradients(batch)
        
        processed_values = None
        if self.post_processing is not None:
            predictions = self.post_processing(batch)
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            
            if post_processing_name == 'epc_output':
                processed_values = {'epc_mat': predictions['epc_mat'].detach().cpu().numpy()}
            else:
                raise NotImplementedError(f"Post-processing type {post_processing_name} not implemented")
        else:
            predictions = self(batch)
        
        test_loss = self.calculate_loss(batch, predictions, 'test')
        self.log("test/total_loss", test_loss, on_step=False, on_epoch=True)
        self.log_metrics(batch, predictions, "test")
        
        # Collect outputs for epoch-end processing
        outputs_pred, outputs_target = {}, {}
        for loss_dict in self.losses:
            if "target" in loss_dict:
                outputs_pred[loss_dict["prediction"]] = predictions[loss_dict["prediction"]].detach().cpu().numpy()  
                target = self._get_target_tensor(batch, predictions, loss_dict["target"])
                outputs_target[loss_dict["target"]] = target.detach().cpu().numpy()
                
        return {
            'pred': outputs_pred, 
            'target': outputs_target, 
            'processed_values': processed_values
        }

    def test_epoch_end(self, test_step_outputs: List[Dict]) -> None:
        """
        Process and log test results at the end of testing.
        
        Parameters
        ----------
        test_step_outputs : List[Dict]
            List of outputs from all test steps
        """
        # Create output directory if it doesn't exist
        log_dir = self.trainer.logger.log_dir
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # Save predictions and targets
        self._save_predictions_and_targets(test_step_outputs, log_dir)
        
        # Generate and log scatter plots
        self._plot_prediction_vs_target(test_step_outputs, mode='test')
        
        # Save post-processed values if available
        if self.post_processing is not None:
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            
            if post_processing_name == 'epc_output':
                processed_values = np.concatenate([
                    out['processed_values']["epc_mat"] for out in test_step_outputs if out['processed_values'] is not None
                ])
                np.save(os.path.join(log_dir, 'processed_values_epc_mat.npy'), processed_values)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data
            
        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing model predictions
        """
        self._enable_position_gradients(batch)
        representation = self.representation(batch)
        predictions = self.output_module(batch, representation)
        return predictions

    def log_metrics(self, batch: Dict[str, torch.Tensor], 
                   predictions: Dict[str, torch.Tensor], 
                   mode: str) -> None:
        """
        Log evaluation metrics for the current batch.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('validation' or 'test')
        """
        for metric_dict in self.metrics:
            metric_fn = metric_dict["metric"]
            self._configure_metric_if_needed(metric_fn)
            
            if "target" in metric_dict:
                prediction = predictions[metric_dict["prediction"]]
                target = self._get_target_tensor(batch, predictions, metric_dict["target"])
                metric_value = self._evaluate_metric(
                    metric_fn,
                    batch,
                    metric_dict["prediction"],
                    prediction,
                    target,
                ).detach().item()
            else:
                metric_value = metric_fn(predictions[metric_dict["prediction"]]).detach().item()
                
            # Get metric name
            metric_name = getattr(metric_fn, "name", type(metric_fn).__name__.split(".")[-1])
            
            # Log the metric
            self.log(
                f"{mode}/{metric_name}_{metric_dict['prediction']}",
                metric_value,
                on_step=False,
                on_epoch=True,
            )

    def configure_optimizers(self) -> Dict:
        """
        Configure optimizers and learning rate schedulers.
        
        Returns
        -------
        Dict
            Configuration dictionary for PyTorch Lightning
        """
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.lr,
            eps=self.epsilon,
            betas=(self.beta1, self.beta2),
            weight_decay=0.0,
            amsgrad=self.amsgrad
        )
        
        scheduler = {
            "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=self.lr_decay,
                patience=self.lr_patience,
                threshold=1e-6,
                cooldown=self.lr_patience // 2,
                min_lr=1e-6,
            ),
            "monitor": self.lr_monitor,
            "interval": "epoch",
            "frequency": 1,
            "strict": True,
        }
        
        return [optimizer], [scheduler]

    def _enable_position_gradients(self, batch: Dict[str, torch.Tensor]) -> None:
        """
        Enable gradients for position vectors if derivatives are required.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data including position vectors
        """
        if self.requires_derivatives and hasattr(batch, 'pos'):
            batch.pos.requires_grad_()
        if self.requires_frequency_derivatives and hasattr(batch, 'w'):
            # OMEGAEncoding writes its embedded output back to the ``w`` field.
            # Keep the original scalar omega tensor so autograd derivative
            # losses differentiate with respect to omega, not the embedding.
            batch.frequency_derivative_w = batch.w
            batch.frequency_derivative_w.requires_grad_()

    def _prepare_data_for_scatter_plot(self, pred: np.ndarray, target: np.ndarray) -> tuple:
        """
        Prepare complex data for scatter plotting and handle subsampling.
        
        Parameters
        ----------
        pred : np.ndarray
            Array of prediction values
        target : np.ndarray
            Array of target values
            
        Returns
        -------
        tuple
            Processed prediction and target arrays ready for scatter plotting
        """
        # Handle complex data
        if (pred.dtype == np.complex64) and (target.dtype == np.complex64):
            # Check if we need absolute values or real/imag components
            for loss_dict in self.losses:
                if hasattr(loss_dict.get('metric', None), 'name'):
                    lossname = loss_dict['metric'].name
                elif loss_dict.get('metric', None) is not None:
                    lossname = type(loss_dict['metric']).__name__.split(".")[-1]
                else:
                    lossname = ""
                    
                if lossname.lower() == 'abs_mae':
                    pred = np.absolute(pred)
                    target = np.absolute(target)
                    break
            else:
                # Default handling for complex numbers
                pred = np.concatenate([pred.real, pred.imag], axis=-1)
                target = np.concatenate([target.real, target.imag], axis=-1)
        
        # Subsample if too many points
        if pred.size > self.max_points_to_scatter:
            random_state = np.random.RandomState(seed=42)
            perm = random_state.permutation(np.arange(pred.size))
            pred = pred.reshape(-1)[perm[:self.max_points_to_scatter]]
            target = target.reshape(-1)[perm[:self.max_points_to_scatter]]
            
        return pred.reshape(-1), target.reshape(-1)

    def _plot_prediction_vs_target(self, step_outputs: List[Dict], mode: str) -> None:
        """
        Create and log scatter plots comparing predictions to targets.
        
        Parameters
        ----------
        step_outputs : List[Dict]
            List of outputs from validation or test steps
        mode : str
            Current mode ('validation' or 'test')
        """
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in step_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = np.concatenate([out['pred'][pred_key] for out in step_outputs])
                target = np.concatenate([out['target'][target_key] for out in step_outputs])
                
                # Prepare data for plotting
                plot_pred, plot_target = self._prepare_data_for_scatter_plot(pred, target)
                
                # Create and log the scatter plot
                figure = scatter_plot(plot_pred, plot_target)
                figname = f'PredVSTarget_{pred_key}'
                self.logger.experiment.add_figure(
                    f'{mode}/{figname}', figure, global_step=self.global_step
                )

    def _save_predictions_and_targets(self, test_outputs: List[Dict], log_dir: str) -> None:
        """
        Save prediction and target arrays to disk.
        
        Parameters
        ----------
        test_outputs : List[Dict]
            List of outputs from test steps
        log_dir : str
            Directory to save the arrays
        """
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in test_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = np.concatenate([out['pred'][pred_key] for out in test_outputs])
                target = np.concatenate([out['target'][target_key] for out in test_outputs])
                
                # Save to disk
                np.save(os.path.join(log_dir, f'prediction_{pred_key}.npy'), pred)
                np.save(os.path.join(log_dir, f'target_{target_key}.npy'), target)
