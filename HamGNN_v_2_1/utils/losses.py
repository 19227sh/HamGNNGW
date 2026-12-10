# HamGNNGW modification notice (recorded 2026-12-10):
# This file differs from QuantumLab-ZY/HamGNN commit 89b4860e28b8bf7ea7ea08f677e5fc4987aeb394.
# H/SE training changes are described in THIRD_PARTY_NOTICES.md and
# third_party/hamgnn_file_comparison.json; original notices are retained.
import copy
import math
import torch
import torch.nn as nn
from typing import Optional, Union

class cosine_similarity_loss(nn.Module):
    def __init__(self):
        super(cosine_similarity_loss, self).__init__()

    def forward(self, pred, target):
        vec_product = torch.sum(pred*target, dim=-1)
        pred_norm = torch.norm(pred, p=2, dim=-1)
        target_norm = torch.norm(target, p=2, dim=-1)
        loss = torch.tensor(1.0).type_as(
            pred) - vec_product/(pred_norm*target_norm)
        loss = torch.mean(loss)
        return loss

class sum_zero_loss(nn.Module):
    def __init__(self):
        super(sum_zero_loss, self).__init__()

    def forward(self, pred, target):
        loss = torch.sum(pred, dim=0).pow(2).sum(dim=-1).sqrt()
        return loss

class Euclidean_loss(nn.Module):
    def __init__(self):
        super(Euclidean_loss, self).__init__()

    def forward(self, pred, target):
        dist = (pred - target).pow(2).sum(dim=-1).sqrt()
        loss = torch.mean(dist)
        return loss

class RMSELoss(nn.Module):
    def __init__(self):
        super(RMSELoss, self).__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        return torch.sqrt(self.mse(pred, target))


class _FrequencyWeightedLossMixin:
    def __init__(self, frequency_weights=None):
        self.requires_freq_weights = True
        self.frequency_weights = None
        if frequency_weights is not None:
            self.set_frequency_weights(frequency_weights)

    def set_frequency_weights(self, frequency_weights):
        if frequency_weights is None:
            self.frequency_weights = None
            return
        if isinstance(frequency_weights, torch.Tensor):
            weights_tensor = frequency_weights.detach().clone().to(dtype=torch.float32)
        else:
            weights_tensor = torch.tensor(list(frequency_weights), dtype=torch.float32)
        if weights_tensor.ndim != 1:
            raise ValueError(
                "frequency_weights must be a 1D sequence of per-frequency weights."
            )
        self.frequency_weights = weights_tensor

    @staticmethod
    def _weighted_mean(per_sample_loss, sample_weights: Optional[torch.Tensor]):
        if sample_weights is None:
            return per_sample_loss.mean()
        weights = sample_weights.to(device=per_sample_loss.device, dtype=per_sample_loss.dtype)
        weights = weights.reshape(-1)
        if weights.shape[0] != per_sample_loss.shape[0]:
            raise ValueError(
                "Sample weights length does not match the first dimension of the loss tensor."
            )
        return torch.sum(per_sample_loss * weights) / torch.clamp(weights.sum(), min=1e-12)


class _BatchContextLossMixin:
    def __init__(self):
        self.requires_batch_context = True


class _FrequencyStructureLossBase(nn.Module, _FrequencyWeightedLossMixin, _BatchContextLossMixin):
    def __init__(self, order, reduction="mae", frequency_weights=None, name=None):
        nn.Module.__init__(self)
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)
        _BatchContextLossMixin.__init__(self)
        if order not in (1, 2):
            raise ValueError("Frequency structure loss only supports first- or second-order differences.")
        if reduction not in ("mae", "mse"):
            raise ValueError("Frequency structure loss reduction must be 'mae' or 'mse'.")
        self.order = order
        self.reduction = reduction
        self.name = name or f"frequency_order{order}_{reduction}"

    def _compute_difference_error(self, pred_tensor, target_tensor):
        if self.order == 1:
            pred_term = pred_tensor[1:] - pred_tensor[:-1]
            target_term = target_tensor[1:] - target_tensor[:-1]
        else:
            pred_term = pred_tensor[2:] - 2.0 * pred_tensor[1:-1] + pred_tensor[:-2]
            target_term = target_tensor[2:] - 2.0 * target_tensor[1:-1] + target_tensor[:-2]

        diff = pred_term - target_term
        if self.reduction == "mae":
            return torch.abs(diff).reshape(diff.shape[0], -1).mean(dim=-1)
        return diff.pow(2).reshape(diff.shape[0], -1).mean(dim=-1)

    def _compute_pair_weights(self, freq_index):
        if self.frequency_weights is None:
            return None
        device = freq_index.device
        weights = self.frequency_weights.to(device=device)
        if torch.any(freq_index < 0) or torch.any(freq_index >= weights.numel()):
            raise ValueError(
                "Frequency structure loss received freq_index values outside the configured frequency_weights range."
            )
        if self.order == 1:
            return 0.5 * (weights[freq_index[1:]] + weights[freq_index[:-1]])
        return (weights[freq_index[2:]] + weights[freq_index[1:-1]] + weights[freq_index[:-2]]) / 3.0

    def forward(
        self,
        pred,
        target,
        graph_pred: Optional[torch.Tensor] = None,
        graph_target: Optional[torch.Tensor] = None,
        graph_mask: Optional[torch.Tensor] = None,
        graph_freq_index: Optional[torch.Tensor] = None,
        graph_structure_id: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if graph_pred is None or graph_target is None or graph_freq_index is None or graph_structure_id is None:
            return pred.new_zeros(())

        if graph_mask is None:
            graph_mask = torch.ones(
                graph_pred.shape[:2],
                dtype=torch.bool,
                device=graph_pred.device,
            )

        graph_freq_index = graph_freq_index.reshape(-1).to(device=graph_pred.device, dtype=torch.long)
        graph_structure_id = graph_structure_id.reshape(-1).to(device=graph_pred.device, dtype=torch.long)
        unique_structure_ids = torch.unique(graph_structure_id, sorted=False)

        per_pair_losses = []
        per_pair_weights = []
        for structure_id in unique_structure_ids.tolist():
            structure_mask = graph_structure_id == structure_id
            structure_indices = torch.nonzero(structure_mask, as_tuple=False).reshape(-1)
            if structure_indices.numel() < (self.order + 1):
                continue

            structure_freq = graph_freq_index[structure_indices]
            sorted_order = torch.argsort(structure_freq)
            structure_indices = structure_indices[sorted_order]
            structure_freq = structure_freq[sorted_order]

            valid_rows = graph_mask[structure_indices].all(dim=0)
            if not torch.any(valid_rows):
                continue

            structure_pred = graph_pred[structure_indices][:, valid_rows]
            structure_target = graph_target[structure_indices][:, valid_rows]
            pair_loss = self._compute_difference_error(structure_pred, structure_target)
            if pair_loss.numel() == 0:
                continue

            per_pair_losses.append(pair_loss)
            pair_weights = self._compute_pair_weights(structure_freq)
            if pair_weights is not None:
                per_pair_weights.append(pair_weights)

        if not per_pair_losses:
            return pred.new_zeros(())

        stacked_losses = torch.cat(per_pair_losses, dim=0)
        if per_pair_weights:
            stacked_weights = torch.cat(per_pair_weights, dim=0)
        else:
            stacked_weights = None
        return self._weighted_mean(stacked_losses, stacked_weights)


class FrequencyDiffMAELoss(_FrequencyStructureLossBase):
    def __init__(self, frequency_weights=None):
        super(FrequencyDiffMAELoss, self).__init__(
            order=1,
            reduction="mae",
            frequency_weights=frequency_weights,
            name="frequency_diff_mae",
        )


class WeightedFrequencyDiffMAELoss(FrequencyDiffMAELoss):
    def __init__(self, frequency_weights=None):
        super(WeightedFrequencyDiffMAELoss, self).__init__(frequency_weights=frequency_weights)
        self.name = "weighted_frequency_diff_mae"


class FrequencyCurvatureMAELoss(_FrequencyStructureLossBase):
    def __init__(self, frequency_weights=None):
        super(FrequencyCurvatureMAELoss, self).__init__(
            order=2,
            reduction="mae",
            frequency_weights=frequency_weights,
            name="frequency_curvature_mae",
        )


class WeightedFrequencyCurvatureMAELoss(FrequencyCurvatureMAELoss):
    def __init__(self, frequency_weights=None):
        super(WeightedFrequencyCurvatureMAELoss, self).__init__(frequency_weights=frequency_weights)
        self.name = "weighted_frequency_curvature_mae"


class _MatrixDiagonalMAEBase(nn.Module):
    def __init__(self, matrix_size=None, name="matrix_diagonal_mae"):
        nn.Module.__init__(self)
        self.name = name
        self.matrix_size = int(matrix_size) if matrix_size is not None else None

    def _infer_matrix_size(self, tensor):
        if self.matrix_size is not None:
            return self.matrix_size
        last_dim = int(tensor.shape[-1])
        side = math.isqrt(last_dim)
        if side * side != last_dim:
            raise ValueError(
                "MatrixDiagonalMAELoss needs either a square matrix tensor or a "
                "flattened matrix whose last dimension is a perfect square. "
                "Set matrix_size in YAML if the flattened size is ambiguous."
            )
        return side

    def _extract_diagonal(self, tensor):
        if tensor.ndim >= 3 and tensor.shape[-1] == tensor.shape[-2]:
            return torch.diagonal(tensor, dim1=-2, dim2=-1)

        if tensor.ndim == 2 and self.matrix_size is None and tensor.shape[0] == tensor.shape[1]:
            return torch.diagonal(tensor, dim1=-2, dim2=-1).reshape(1, -1)

        if tensor.ndim < 2:
            raise ValueError("MatrixDiagonalMAELoss expects matrix-like tensors.")

        side = self._infer_matrix_size(tensor)
        if tensor.shape[-1] != side * side:
            raise ValueError(
                f"MatrixDiagonalMAELoss expected last dimension {side * side} "
                f"from matrix_size={side}, got {tensor.shape[-1]}."
            )
        matrix = tensor.reshape(*tensor.shape[:-1], side, side)
        return torch.diagonal(matrix, dim1=-2, dim2=-1)

    def forward(self, pred, target, sample_weights: Optional[torch.Tensor] = None):
        pred_diag = self._extract_diagonal(pred)
        target_diag = self._extract_diagonal(target)
        diff = torch.abs(pred_diag - target_diag)
        if sample_weights is None:
            return diff.mean()
        per_sample_loss = diff.reshape(diff.shape[0], -1).mean(dim=-1)
        return _FrequencyWeightedLossMixin._weighted_mean(per_sample_loss, sample_weights)


class MatrixDiagonalMAELoss(_MatrixDiagonalMAEBase):
    def __init__(self, matrix_size=None):
        super(MatrixDiagonalMAELoss, self).__init__(
            matrix_size=matrix_size,
            name="matrix_diagonal_mae",
        )


class WeightedMatrixDiagonalMAELoss(_MatrixDiagonalMAEBase, _FrequencyWeightedLossMixin):
    def __init__(self, matrix_size=None, frequency_weights=None):
        _MatrixDiagonalMAEBase.__init__(
            self,
            matrix_size=matrix_size,
            name="weighted_matrix_diagonal_mae",
        )
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)


class _KSDiagonalMAEBase(nn.Module):
    """MAE on KS-basis diagonal elements reconstructed from AO block graphs."""

    _PROJECTION_ALIASES = {
        "aims": "aims_inverse",
        "aims_inverse": "aims_inverse",
        "c_dagger_m_c": "aims_inverse",
        "c_m_c": "aims_inverse",
        "overlap_sandwich": "overlap_sandwich",
        "s_m_s": "overlap_sandwich",
        "c_dagger_s_m_s_c": "overlap_sandwich",
    }

    def __init__(
        self,
        name="ks_diagonal_mae",
        projection="aims_inverse",
        kpoint_index=0,
    ):
        nn.Module.__init__(self)
        self.name = name
        self.requires_raw_batch = True
        self.requires_output_module = True
        self.projection = self._resolve_projection(projection)
        self.kpoint_index = int(kpoint_index)

    @classmethod
    def _resolve_projection(cls, projection):
        projection_key = str(projection or "aims_inverse").lower()
        if projection_key not in cls._PROJECTION_ALIASES:
            raise ValueError(
                "Unsupported KS projection mode "
                f"'{projection}'. Supported modes: {sorted(cls._PROJECTION_ALIASES)}."
            )
        return cls._PROJECTION_ALIASES[projection_key]

    @staticmethod
    def _as_graph_list(batch):
        if hasattr(batch, "to_data_list"):
            return batch.to_data_list()
        raise ValueError(
            "KSDiagonalMAELoss requires a torch_geometric Batch with to_data_list()."
        )

    @staticmethod
    def _node_count(graph):
        if hasattr(graph, "node_counts"):
            return int(torch.as_tensor(graph.node_counts).reshape(-1).sum().item())
        if hasattr(graph, "z"):
            return int(graph.z.shape[0])
        raise ValueError("KSDiagonalMAELoss requires graph.z or graph.node_counts.")

    @staticmethod
    def _edge_count(graph):
        if not hasattr(graph, "edge_index"):
            raise ValueError("KSDiagonalMAELoss requires graph.edge_index.")
        return int(graph.edge_index.shape[1])

    @staticmethod
    def _to_device_graph(graph, device):
        if hasattr(graph, "to"):
            return graph.to(device)
        return graph

    @staticmethod
    def _select_kpoint(ks_eigenvectors, kpoint_index):
        if ks_eigenvectors is None:
            raise ValueError("KSDiagonalMAELoss requires graph.ks_eigenvectors.")
        if ks_eigenvectors.ndim == 2:
            return ks_eigenvectors
        if ks_eigenvectors.ndim == 3:
            if ks_eigenvectors.shape[0] <= kpoint_index:
                raise ValueError(
                    "ks_eigenvectors has fewer k-points than kpoint_index="
                    f"{kpoint_index}."
                )
            return ks_eigenvectors[kpoint_index]
        raise ValueError(
            "KSDiagonalMAELoss expects ks_eigenvectors with shape [n, n] "
            "or [n_k, n, n]."
        )

    @staticmethod
    def _basis_indices(output_module, atomic_number, device):
        basis_def = getattr(output_module, "basis_def", None)
        nao_max = int(getattr(output_module, "nao_max"))
        if basis_def is None:
            raise ValueError("KSDiagonalMAELoss requires output_module.basis_def.")
        atomic_number = int(atomic_number)
        if atomic_number not in basis_def:
            raise ValueError(
                f"KSDiagonalMAELoss has no basis_def entry for atomic number {atomic_number}."
            )

        indices = torch.as_tensor(
            basis_def[atomic_number],
            device=device,
            dtype=torch.long,
        ).reshape(-1)
        if indices.numel() == 0:
            return indices

        # HamGNN's active nao_max=14/openmx path stores 0-based indices.  Some
        # older helper routines assumed 1-based lists, so handle both cases here.
        if int(indices.min().item()) >= 1:
            indices = indices - 1

        if torch.any(indices < 0) or torch.any(indices >= nao_max):
            raise ValueError(
                f"basis_def entry for atomic number {atomic_number} is outside "
                f"[0, {nao_max})."
            )
        return indices

    @staticmethod
    def _reconstruct_ao_matrix(output_module, graph, block_tensor):
        node_count = _KSDiagonalMAEBase._node_count(graph)
        edge_count = _KSDiagonalMAEBase._edge_count(graph)
        expected_rows = node_count + edge_count
        if block_tensor.shape[0] != expected_rows:
            raise ValueError(
                "KSDiagonalMAELoss graph block row mismatch: expected "
                f"{expected_rows}, got {block_tensor.shape[0]}."
            )
        onsite_blocks = block_tensor[:node_count]
        offsite_blocks = block_tensor[node_count:expected_rows]
        nao_max = int(getattr(output_module, "nao_max"))
        device = block_tensor.device

        z = graph.z.to(device=device, dtype=torch.long).reshape(-1)
        edge_index = graph.edge_index.to(device=device, dtype=torch.long)
        basis_indices = [
            _KSDiagonalMAEBase._basis_indices(output_module, z_i.item(), device)
            for z_i in z
        ]
        orbital_counts = [int(indices.numel()) for indices in basis_indices]
        orbital_offsets = []
        cursor = 0
        for count in orbital_counts:
            orbital_offsets.append(cursor)
            cursor += count

        full_matrix = block_tensor.new_zeros((cursor, cursor))
        for atom_index, valid_indices in enumerate(basis_indices):
            count = orbital_counts[atom_index]
            offset = orbital_offsets[atom_index]
            block = onsite_blocks[atom_index].reshape(nao_max, nao_max)
            full_matrix[offset:offset + count, offset:offset + count] = block[
                valid_indices[:, None],
                valid_indices[None, :],
            ]

        for edge_index_i in range(edge_count):
            src = int(edge_index[0, edge_index_i].item())
            dst = int(edge_index[1, edge_index_i].item())
            row_indices = basis_indices[src]
            col_indices = basis_indices[dst]
            row_count = orbital_counts[src]
            col_count = orbital_counts[dst]
            row_offset = orbital_offsets[src]
            col_offset = orbital_offsets[dst]
            block = offsite_blocks[edge_index_i].reshape(nao_max, nao_max)
            full_matrix[
                row_offset:row_offset + row_count,
                col_offset:col_offset + col_count,
            ] = block[row_indices[:, None], col_indices[None, :]]

        return full_matrix

    def _project_to_ks(self, ao_matrix, graph, output_module):
        if not hasattr(graph, "ks_eigenvectors"):
            raise ValueError(
                "KSDiagonalMAELoss was requested, but graph.ks_eigenvectors is missing. "
                "Regenerate graph_data*.npz with the updated test_se_w.py/change_graph_w.py."
            )
        c_matrix = self._select_kpoint(graph.ks_eigenvectors, self.kpoint_index)
        c_matrix = c_matrix.to(device=ao_matrix.device)
        if not torch.is_complex(c_matrix):
            c_matrix = c_matrix.to(dtype=torch.complex64)

        matrix = ao_matrix.to(dtype=c_matrix.dtype)
        if self.projection == "aims_inverse":
            # This is the inverse of test_se_w.py:get_nao_matrix:
            # M_AO = S C M_KS C^dagger S and C^dagger S C = I.
            return c_matrix.conj().transpose(-2, -1).matmul(matrix).matmul(c_matrix)

        if not hasattr(graph, "overlap"):
            raise ValueError(
                "projection='overlap_sandwich' requires graph.overlap."
            )
        overlap_matrix = self._reconstruct_ao_matrix(
            output_module,
            graph,
            graph.overlap.to(device=ao_matrix.device),
        ).to(dtype=c_matrix.dtype)
        return (
            c_matrix.conj().transpose(-2, -1)
            .matmul(overlap_matrix)
            .matmul(matrix)
            .matmul(overlap_matrix)
            .matmul(c_matrix)
        )

    @staticmethod
    def _graph_weight(sample_weights, graph_index, row_start, row_count, num_graphs, device, dtype):
        if sample_weights is None:
            return None
        weights = sample_weights.to(device=device, dtype=dtype).reshape(-1)
        if weights.numel() == num_graphs:
            return weights[graph_index]
        if row_start + row_count <= weights.numel():
            return weights[row_start:row_start + row_count].mean()
        raise ValueError(
            "KSDiagonalMAELoss received sample_weights that match neither "
            "graph count nor graph block-row count."
        )

    def forward(
        self,
        pred,
        target,
        batch=None,
        output_module=None,
        sample_weights: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if batch is None or output_module is None:
            raise ValueError(
                "KSDiagonalMAELoss requires both batch and output_module context."
            )

        graphs = self._as_graph_list(batch)
        row_counts = [self._node_count(graph) + self._edge_count(graph) for graph in graphs]
        if sum(row_counts) != pred.shape[0] or target.shape[0] != pred.shape[0]:
            raise ValueError(
                "KSDiagonalMAELoss expects prediction/target rows to be concatenated "
                "onsite+offsite graph blocks."
            )

        graph_losses = []
        graph_weights = []
        row_start = 0
        for graph_index, (graph, row_count) in enumerate(zip(graphs, row_counts)):
            graph = self._to_device_graph(graph, pred.device)
            pred_blocks = pred[row_start:row_start + row_count]
            target_blocks = target[row_start:row_start + row_count]

            pred_ao = self._reconstruct_ao_matrix(output_module, graph, pred_blocks)
            target_ao = self._reconstruct_ao_matrix(output_module, graph, target_blocks)
            pred_ks = self._project_to_ks(pred_ao, graph, output_module)
            target_ks = self._project_to_ks(target_ao, graph, output_module)

            pred_diag = torch.diagonal(pred_ks, dim1=-2, dim2=-1)
            target_diag = torch.diagonal(target_ks, dim1=-2, dim2=-1)
            graph_losses.append(torch.abs(pred_diag - target_diag).mean())

            graph_weight = self._graph_weight(
                sample_weights,
                graph_index,
                row_start,
                row_count,
                len(graphs),
                pred.device,
                pred.real.dtype if torch.is_complex(pred) else pred.dtype,
            )
            if graph_weight is not None:
                graph_weights.append(graph_weight)
            row_start += row_count

        stacked_losses = torch.stack(graph_losses)
        if graph_weights:
            stacked_weights = torch.stack(graph_weights)
        else:
            stacked_weights = None
        return _FrequencyWeightedLossMixin._weighted_mean(stacked_losses, stacked_weights)


class KSDiagonalMAELoss(_KSDiagonalMAEBase):
    def __init__(self, projection="aims_inverse", kpoint_index=0):
        super(KSDiagonalMAELoss, self).__init__(
            name="ks_diagonal_mae",
            projection=projection,
            kpoint_index=kpoint_index,
        )


class WeightedKSDiagonalMAELoss(_KSDiagonalMAEBase, _FrequencyWeightedLossMixin):
    def __init__(self, projection="aims_inverse", kpoint_index=0, frequency_weights=None):
        _KSDiagonalMAEBase.__init__(
            self,
            name="weighted_ks_diagonal_mae",
            projection=projection,
            kpoint_index=kpoint_index,
        )
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)


class _KSDiagonalFrequencyDiffMAEBase(_KSDiagonalMAEBase):
    """MAE on first-order frequency differences of KS-basis diagonal elements."""

    def __init__(
        self,
        name="ks_diagonal_frequency_diff_mae",
        projection="aims_inverse",
        kpoint_index=0,
        require_consecutive=True,
    ):
        super(_KSDiagonalFrequencyDiffMAEBase, self).__init__(
            name=name,
            projection=projection,
            kpoint_index=kpoint_index,
        )
        self.require_consecutive = bool(require_consecutive)

    @staticmethod
    def _graph_scalar_attr(graph, key):
        if not hasattr(graph, key):
            return None
        value = getattr(graph, key)
        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)):
            return int(value)
        value_tensor = torch.as_tensor(value).reshape(-1)
        if value_tensor.numel() == 0:
            return None
        return int(value_tensor[0].item())

    def _graph_ids(self, graph, graph_index):
        structure_id = self._graph_scalar_attr(graph, "structure_id")
        if structure_id is None:
            structure_id = self._graph_scalar_attr(graph, "sample_index")
        if structure_id is None:
            structure_id = graph_index

        frequency_id = self._graph_scalar_attr(graph, "frequency_id")
        if frequency_id is None:
            frequency_id = self._graph_scalar_attr(graph, "freq_index")
        if frequency_id is None:
            raise ValueError(
                "KSDiagonalFrequencyDiffMAELoss requires graph.frequency_id or "
                "graph.freq_index. Use graph_data generated with '<structure>_freq_<index>' "
                "sample keys or attach frequency metadata before training."
            )
        return structure_id, frequency_id

    def forward(
        self,
        pred,
        target,
        batch=None,
        output_module=None,
        sample_weights: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if batch is None or output_module is None:
            raise ValueError(
                "KSDiagonalFrequencyDiffMAELoss requires both batch and output_module context."
            )

        graphs = self._as_graph_list(batch)
        row_counts = [self._node_count(graph) + self._edge_count(graph) for graph in graphs]
        if sum(row_counts) != pred.shape[0] or target.shape[0] != pred.shape[0]:
            raise ValueError(
                "KSDiagonalFrequencyDiffMAELoss expects prediction/target rows to be "
                "concatenated onsite+offsite graph blocks."
            )

        records = []
        row_start = 0
        for graph_index, (graph, row_count) in enumerate(zip(graphs, row_counts)):
            graph = self._to_device_graph(graph, pred.device)
            pred_blocks = pred[row_start:row_start + row_count]
            target_blocks = target[row_start:row_start + row_count]

            pred_ao = self._reconstruct_ao_matrix(output_module, graph, pred_blocks)
            target_ao = self._reconstruct_ao_matrix(output_module, graph, target_blocks)
            pred_ks = self._project_to_ks(pred_ao, graph, output_module)
            target_ks = self._project_to_ks(target_ao, graph, output_module)

            pred_diag = torch.diagonal(pred_ks, dim1=-2, dim2=-1)
            target_diag = torch.diagonal(target_ks, dim1=-2, dim2=-1)
            structure_id, frequency_id = self._graph_ids(graph, graph_index)

            graph_weight = self._graph_weight(
                sample_weights,
                graph_index,
                row_start,
                row_count,
                len(graphs),
                pred.device,
                pred.real.dtype if torch.is_complex(pred) else pred.dtype,
            )
            records.append(
                {
                    "structure_id": structure_id,
                    "frequency_id": frequency_id,
                    "pred_diag": pred_diag,
                    "target_diag": target_diag,
                    "weight": graph_weight,
                }
            )
            row_start += row_count

        grouped_records = {}
        for record in records:
            grouped_records.setdefault(record["structure_id"], []).append(record)

        pair_losses = []
        pair_weights = []
        for structure_records in grouped_records.values():
            if len(structure_records) < 2:
                continue
            structure_records = sorted(
                structure_records,
                key=lambda item: item["frequency_id"],
            )
            freq_ids = torch.tensor(
                [item["frequency_id"] for item in structure_records],
                device=pred.device,
                dtype=torch.long,
            )
            pred_stack = torch.stack([item["pred_diag"] for item in structure_records], dim=0)
            target_stack = torch.stack([item["target_diag"] for item in structure_records], dim=0)

            pred_diff = pred_stack[1:] - pred_stack[:-1]
            target_diff = target_stack[1:] - target_stack[:-1]
            diff_loss = torch.abs(pred_diff - target_diff).reshape(pred_diff.shape[0], -1).mean(dim=-1)

            if self.require_consecutive:
                valid_pairs = (freq_ids[1:] - freq_ids[:-1]) == 1
                if not torch.any(valid_pairs):
                    continue
                diff_loss = diff_loss[valid_pairs]
            else:
                valid_pairs = None

            pair_losses.append(diff_loss)

            weights = [item["weight"] for item in structure_records]
            if all(weight is not None for weight in weights):
                weight_stack = torch.stack(weights)
                weight_pairs = 0.5 * (weight_stack[1:] + weight_stack[:-1])
                if valid_pairs is not None:
                    weight_pairs = weight_pairs[valid_pairs]
                pair_weights.append(weight_pairs)

        if not pair_losses:
            return pred.new_zeros(())

        stacked_losses = torch.cat(pair_losses, dim=0)
        if pair_weights:
            stacked_weights = torch.cat(pair_weights, dim=0)
        else:
            stacked_weights = None
        return _FrequencyWeightedLossMixin._weighted_mean(stacked_losses, stacked_weights)


class KSDiagonalFrequencyDiffMAELoss(_KSDiagonalFrequencyDiffMAEBase):
    def __init__(self, projection="aims_inverse", kpoint_index=0, require_consecutive=True):
        super(KSDiagonalFrequencyDiffMAELoss, self).__init__(
            name="ks_diagonal_frequency_diff_mae",
            projection=projection,
            kpoint_index=kpoint_index,
            require_consecutive=require_consecutive,
        )


class WeightedKSDiagonalFrequencyDiffMAELoss(
    _KSDiagonalFrequencyDiffMAEBase,
    _FrequencyWeightedLossMixin,
):
    def __init__(
        self,
        projection="aims_inverse",
        kpoint_index=0,
        require_consecutive=True,
        frequency_weights=None,
    ):
        _KSDiagonalFrequencyDiffMAEBase.__init__(
            self,
            name="weighted_ks_diagonal_frequency_diff_mae",
            projection=projection,
            kpoint_index=kpoint_index,
            require_consecutive=require_consecutive,
        )
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)


class _KSDiagonalAutogradDerivativeMAEBase(_KSDiagonalMAEBase):
    """MAE between d/dw of predicted KS diagonals and stored true derivatives."""

    _COMPONENTS = ("complex", "real", "imag")

    def __init__(
        self,
        name="ks_diagonal_autograd_derivative_mae",
        projection="aims_inverse",
        kpoint_index=0,
        component="complex",
        target_scale=1.0,
        create_graph=True,
    ):
        super(_KSDiagonalAutogradDerivativeMAEBase, self).__init__(
            name=name,
            projection=projection,
            kpoint_index=kpoint_index,
        )
        component = str(component or "complex").lower()
        if component not in self._COMPONENTS:
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss component must be one of "
                f"{self._COMPONENTS}, got {component!r}."
            )
        self.component = component
        self.target_scale = float(target_scale)
        self.create_graph = bool(create_graph)
        self.requires_frequency_derivative = True

    @staticmethod
    def _get_w_tensor(batch, device, frequency_derivative_input=None):
        if frequency_derivative_input is None:
            if not hasattr(batch, "w"):
                raise ValueError(
                    "KSDiagonalAutogradDerivativeMAELoss requires batch.w. "
                    "Use frequency-split graph_data generated by change_graph_w.py."
                )
            w_tensor = batch.w
        else:
            w_tensor = frequency_derivative_input

        if w_tensor is None:
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss requires batch.w. "
                "Use frequency-split graph_data generated by change_graph_w.py."
            )
        if not isinstance(w_tensor, torch.Tensor):
            w_tensor = torch.as_tensor(w_tensor, device=device, dtype=torch.float32)
        if w_tensor.device != device:
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss received batch.w on a "
                "different device from prediction. Move the batch to the model "
                "device before forward."
            )
        return w_tensor

    def _scalar_derivative_wrt_graph_w(self, value, w_tensor, graph_index):
        grad = torch.autograd.grad(
            value,
            w_tensor,
            retain_graph=True,
            create_graph=self.create_graph,
            allow_unused=True,
        )[0]
        if grad is None:
            grad = torch.zeros_like(w_tensor)
        return grad.reshape(-1)[graph_index]

    def _diag_derivative_wrt_graph_w(self, pred_diag, w_tensor, graph_index):
        if not w_tensor.requires_grad:
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss requires batch.w.requires_grad=True. "
                "Model._enable_position_gradients should enable it automatically "
                "when this loss is configured."
            )

        deriv_values = []
        pred_diag_flat = pred_diag.reshape(-1)
        for value in pred_diag_flat:
            if self.component == "real":
                deriv_values.append(
                    self._scalar_derivative_wrt_graph_w(value.real, w_tensor, graph_index)
                )
            elif self.component == "imag":
                if torch.is_complex(value):
                    deriv_values.append(
                        self._scalar_derivative_wrt_graph_w(value.imag, w_tensor, graph_index)
                    )
                else:
                    deriv_values.append(value.new_zeros(()))
            elif torch.is_complex(value):
                deriv_real = self._scalar_derivative_wrt_graph_w(
                    value.real,
                    w_tensor,
                    graph_index,
                )
                deriv_imag = self._scalar_derivative_wrt_graph_w(
                    value.imag,
                    w_tensor,
                    graph_index,
                )
                deriv_values.append(torch.complex(deriv_real, deriv_imag))
            else:
                deriv_values.append(
                    self._scalar_derivative_wrt_graph_w(value, w_tensor, graph_index)
                )

        return torch.stack(deriv_values).reshape_as(pred_diag)

    def _component_error(self, pred_deriv_diag, target_deriv_diag):
        if self.component == "real":
            return torch.abs(pred_deriv_diag - target_deriv_diag.real)
        if self.component == "imag":
            target_component = (
                target_deriv_diag.imag
                if torch.is_complex(target_deriv_diag)
                else target_deriv_diag
            )
            return torch.abs(pred_deriv_diag - target_component)
        diff = pred_deriv_diag - target_deriv_diag
        return torch.abs(diff)

    def forward(
        self,
        pred,
        target,
        batch=None,
        output_module=None,
        sample_weights: Optional[torch.Tensor] = None,
        frequency_derivative_input: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if batch is None or output_module is None:
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss requires both batch and output_module context."
            )

        graphs = self._as_graph_list(batch)
        w_tensor = self._get_w_tensor(
            batch,
            pred.device,
            frequency_derivative_input=frequency_derivative_input,
        )
        if w_tensor.numel() != len(graphs):
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss expects one scalar w per graph; "
                f"got batch.w with {w_tensor.numel()} values for {len(graphs)} graphs."
            )

        row_counts = [self._node_count(graph) + self._edge_count(graph) for graph in graphs]
        if sum(row_counts) != pred.shape[0] or target.shape[0] != pred.shape[0]:
            raise ValueError(
                "KSDiagonalAutogradDerivativeMAELoss expects prediction rows and "
                "derivative target rows to be concatenated onsite+offsite graph blocks. "
                "Set target: hamiltonian_deriv in YAML."
            )

        graph_losses = []
        graph_weights = []
        row_start = 0
        for graph_index, (graph, row_count) in enumerate(zip(graphs, row_counts)):
            graph = self._to_device_graph(graph, pred.device)
            pred_blocks = pred[row_start:row_start + row_count]
            target_deriv_blocks = target[row_start:row_start + row_count]

            pred_ao = self._reconstruct_ao_matrix(output_module, graph, pred_blocks)
            target_deriv_ao = self._reconstruct_ao_matrix(
                output_module,
                graph,
                target_deriv_blocks,
            )
            pred_ks = self._project_to_ks(pred_ao, graph, output_module)
            target_deriv_ks = self._project_to_ks(target_deriv_ao, graph, output_module)

            pred_diag = torch.diagonal(pred_ks, dim1=-2, dim2=-1)
            target_deriv_diag = (
                torch.diagonal(target_deriv_ks, dim1=-2, dim2=-1)
                * self.target_scale
            )
            pred_deriv_diag = self._diag_derivative_wrt_graph_w(
                pred_diag,
                w_tensor,
                graph_index,
            )

            graph_losses.append(
                self._component_error(pred_deriv_diag, target_deriv_diag).mean()
            )
            graph_weight = self._graph_weight(
                sample_weights,
                graph_index,
                row_start,
                row_count,
                len(graphs),
                pred.device,
                pred.real.dtype if torch.is_complex(pred) else pred.dtype,
            )
            if graph_weight is not None:
                graph_weights.append(graph_weight)
            row_start += row_count

        stacked_losses = torch.stack(graph_losses)
        if graph_weights:
            stacked_weights = torch.stack(graph_weights)
        else:
            stacked_weights = None
        return _FrequencyWeightedLossMixin._weighted_mean(stacked_losses, stacked_weights)


class KSDiagonalAutogradDerivativeMAELoss(_KSDiagonalAutogradDerivativeMAEBase):
    def __init__(
        self,
        projection="aims_inverse",
        kpoint_index=0,
        component="complex",
        target_scale=1.0,
        create_graph=True,
    ):
        super(KSDiagonalAutogradDerivativeMAELoss, self).__init__(
            name="ks_diagonal_autograd_derivative_mae",
            projection=projection,
            kpoint_index=kpoint_index,
            component=component,
            target_scale=target_scale,
            create_graph=create_graph,
        )


class WeightedKSDiagonalAutogradDerivativeMAELoss(
    _KSDiagonalAutogradDerivativeMAEBase,
    _FrequencyWeightedLossMixin,
):
    def __init__(
        self,
        projection="aims_inverse",
        kpoint_index=0,
        component="complex",
        target_scale=1.0,
        create_graph=True,
        frequency_weights=None,
    ):
        _KSDiagonalAutogradDerivativeMAEBase.__init__(
            self,
            name="weighted_ks_diagonal_autograd_derivative_mae",
            projection=projection,
            kpoint_index=kpoint_index,
            component=component,
            target_scale=target_scale,
            create_graph=create_graph,
        )
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)


class WeightedL1Loss(nn.Module, _FrequencyWeightedLossMixin):
    def __init__(self, frequency_weights=None):
        nn.Module.__init__(self)
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)
        self.name = "weighted_mae"

    def forward(self, pred, target, sample_weights: Optional[torch.Tensor] = None):
        per_sample_loss = torch.abs(pred - target).reshape(pred.shape[0], -1).mean(dim=-1)
        return self._weighted_mean(per_sample_loss, sample_weights)


class WeightedMSELoss(nn.Module, _FrequencyWeightedLossMixin):
    def __init__(self, frequency_weights=None):
        nn.Module.__init__(self)
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)
        self.name = "weighted_mse"

    def forward(self, pred, target, sample_weights: Optional[torch.Tensor] = None):
        per_sample_loss = (pred - target).pow(2).reshape(pred.shape[0], -1).mean(dim=-1)
        return self._weighted_mean(per_sample_loss, sample_weights)

class IrrepMSELoss(nn.Module):
    """MSE averaged by irrep blocks instead of by raw component count."""
    def __init__(self, component_dims=None):
        super(IrrepMSELoss, self).__init__()
        self.name = "irrep_mse"
        self.requires_component_dims = True
        self.component_dims = None
        if component_dims is not None:
            self.set_component_dims(component_dims)

    def set_component_dims(self, component_dims):
        self.component_dims = [int(dim) for dim in component_dims]

    def forward(self, pred, target):
        diff_sq = (pred - target).pow(2)
        if self.component_dims is None:
            return torch.mean(diff_sq)

        if sum(self.component_dims) != diff_sq.shape[-1]:
            raise ValueError(
                "IrrepMSELoss component dimensions sum to "
                f"{sum(self.component_dims)}, but prediction has "
                f"last dimension {diff_sq.shape[-1]}."
            )

        block_losses = []
        start = 0
        for dim in self.component_dims:
            block = diff_sq[..., start:start + dim]
            block_losses.append(block.sum(dim=-1) / dim)
            start += dim

        return torch.stack(block_losses, dim=-1).mean()

    def per_sample_loss(self, pred, target):
        diff_sq = (pred - target).pow(2)
        if self.component_dims is None:
            return diff_sq.reshape(diff_sq.shape[0], -1).mean(dim=-1)

        if sum(self.component_dims) != diff_sq.shape[-1]:
            raise ValueError(
                "IrrepMSELoss component dimensions sum to "
                f"{sum(self.component_dims)}, but prediction has "
                f"last dimension {diff_sq.shape[-1]}."
            )

        block_losses = []
        start = 0
        for dim in self.component_dims:
            block = diff_sq[..., start:start + dim]
            block_losses.append(block.sum(dim=-1) / dim)
            start += dim
        return torch.stack(block_losses, dim=-1).mean(dim=-1)

class IrrepRMSELoss(IrrepMSELoss):
    def __init__(self, component_dims=None):
        super(IrrepRMSELoss, self).__init__(component_dims=component_dims)
        self.name = "irrep_rmse"

    def forward(self, pred, target):
        return torch.sqrt(super().forward(pred, target))


class WeightedIrrepMSELoss(IrrepMSELoss, _FrequencyWeightedLossMixin):
    def __init__(self, component_dims=None, frequency_weights=None):
        IrrepMSELoss.__init__(self, component_dims=component_dims)
        _FrequencyWeightedLossMixin.__init__(self, frequency_weights=frequency_weights)
        self.name = "weighted_irrep_mse"

    def forward(self, pred, target, sample_weights: Optional[torch.Tensor] = None):
        per_sample_loss = self.per_sample_loss(pred, target)
        return self._weighted_mean(per_sample_loss, sample_weights)


class WeightedIrrepRMSELoss(WeightedIrrepMSELoss):
    def __init__(self, component_dims=None, frequency_weights=None):
        super(WeightedIrrepRMSELoss, self).__init__(
            component_dims=component_dims,
            frequency_weights=frequency_weights,
        )
        self.name = "weighted_irrep_rmse"

    def forward(self, pred, target, sample_weights: Optional[torch.Tensor] = None):
        return torch.sqrt(super().forward(pred, target, sample_weights=sample_weights))

_BASE_TO_WEIGHTED_METRIC = {
    "mae": "weighted_mae",
    "mse": "weighted_mse",
    "irrep_mse": "weighted_irrep_mse",
    "irrep_rmse": "weighted_irrep_rmse",
    "frequency_diff_mae": "weighted_frequency_diff_mae",
    "frequency_curvature_mae": "weighted_frequency_curvature_mae",
    "matrix_diagonal_mae": "weighted_matrix_diagonal_mae",
    "ks_diagonal_mae": "weighted_ks_diagonal_mae",
    "ks_diagonal_frequency_diff_mae": "weighted_ks_diagonal_frequency_diff_mae",
    "ks_diagonal_autograd_derivative_mae": "weighted_ks_diagonal_autograd_derivative_mae",
}

_WEIGHTED_TO_BASE_METRIC = {
    weighted_name: base_name for base_name, weighted_name in _BASE_TO_WEIGHTED_METRIC.items()
}


def _resolve_metric_name(metric_name: str, use_frequency_weights: bool) -> str:
    metric_name_lower = metric_name.lower()
    if use_frequency_weights:
        if metric_name_lower in _BASE_TO_WEIGHTED_METRIC:
            return _BASE_TO_WEIGHTED_METRIC[metric_name_lower]
        if metric_name_lower in _WEIGHTED_TO_BASE_METRIC:
            return metric_name_lower
        raise ValueError(
            f"Metric '{metric_name}' does not support frequency-weighted mode. "
            f"Supported base metrics: {sorted(_BASE_TO_WEIGHTED_METRIC.keys())}."
        )
    if metric_name_lower in _WEIGHTED_TO_BASE_METRIC:
        return _WEIGHTED_TO_BASE_METRIC[metric_name_lower]
    return metric_name_lower


def parse_metric_func(losses_list: Union[list, tuple] = None):
    if losses_list is None:
        return losses_list

    parsed_losses = []
    for raw_loss_dict in losses_list:
        loss_dict = copy.deepcopy(raw_loss_dict)
        if not loss_dict.get('enabled', True):
            continue

        metric_name = loss_dict['metric']
        if not isinstance(metric_name, str):
            parsed_losses.append(loss_dict)
            continue

        use_frequency_weights = bool(loss_dict.get('use_frequency_weights', False))
        if use_frequency_weights and loss_dict.get('frequency_weights') is None:
            raise ValueError(
                f"Metric '{metric_name}' sets use_frequency_weights=True but provides no frequency_weights."
            )
        resolved_metric_name = _resolve_metric_name(metric_name, use_frequency_weights)
        loss_dict['metric'] = resolved_metric_name

        if resolved_metric_name == 'mse':
            loss_dict['metric'] = nn.MSELoss()
        elif resolved_metric_name == 'mae':
            loss_dict['metric'] = nn.L1Loss()
        elif resolved_metric_name == 'cosine_similarity':
            loss_dict['metric'] = cosine_similarity_loss()
        elif resolved_metric_name == 'sum_zero':
            loss_dict['metric'] = sum_zero_loss()
        elif resolved_metric_name == 'euclidean_loss':
            loss_dict['metric'] = Euclidean_loss()
        elif resolved_metric_name == 'rmse':
            loss_dict['metric'] = RMSELoss()
        elif resolved_metric_name == 'irrep_mse':
            loss_dict['metric'] = IrrepMSELoss(loss_dict.get('component_dims'))
        elif resolved_metric_name == 'irrep_rmse':
            loss_dict['metric'] = IrrepRMSELoss(loss_dict.get('component_dims'))
        elif resolved_metric_name == 'weighted_mse':
            loss_dict['metric'] = WeightedMSELoss(loss_dict.get('frequency_weights'))
        elif resolved_metric_name == 'weighted_mae':
            loss_dict['metric'] = WeightedL1Loss(loss_dict.get('frequency_weights'))
        elif resolved_metric_name == 'weighted_irrep_mse':
            loss_dict['metric'] = WeightedIrrepMSELoss(
                component_dims=loss_dict.get('component_dims'),
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'weighted_irrep_rmse':
            loss_dict['metric'] = WeightedIrrepRMSELoss(
                component_dims=loss_dict.get('component_dims'),
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'frequency_diff_mae':
            loss_dict['metric'] = FrequencyDiffMAELoss()
        elif resolved_metric_name == 'weighted_frequency_diff_mae':
            loss_dict['metric'] = WeightedFrequencyDiffMAELoss(
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'frequency_curvature_mae':
            loss_dict['metric'] = FrequencyCurvatureMAELoss()
        elif resolved_metric_name == 'weighted_frequency_curvature_mae':
            loss_dict['metric'] = WeightedFrequencyCurvatureMAELoss(
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'matrix_diagonal_mae':
            loss_dict['metric'] = MatrixDiagonalMAELoss(
                matrix_size=loss_dict.get('matrix_size'),
            )
        elif resolved_metric_name == 'weighted_matrix_diagonal_mae':
            loss_dict['metric'] = WeightedMatrixDiagonalMAELoss(
                matrix_size=loss_dict.get('matrix_size'),
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'ks_diagonal_mae':
            loss_dict['metric'] = KSDiagonalMAELoss(
                projection=loss_dict.get('projection', 'aims_inverse'),
                kpoint_index=loss_dict.get('kpoint_index', 0),
            )
        elif resolved_metric_name == 'weighted_ks_diagonal_mae':
            loss_dict['metric'] = WeightedKSDiagonalMAELoss(
                projection=loss_dict.get('projection', 'aims_inverse'),
                kpoint_index=loss_dict.get('kpoint_index', 0),
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'ks_diagonal_frequency_diff_mae':
            loss_dict['metric'] = KSDiagonalFrequencyDiffMAELoss(
                projection=loss_dict.get('projection', 'aims_inverse'),
                kpoint_index=loss_dict.get('kpoint_index', 0),
                require_consecutive=loss_dict.get('require_consecutive', True),
            )
        elif resolved_metric_name == 'weighted_ks_diagonal_frequency_diff_mae':
            loss_dict['metric'] = WeightedKSDiagonalFrequencyDiffMAELoss(
                projection=loss_dict.get('projection', 'aims_inverse'),
                kpoint_index=loss_dict.get('kpoint_index', 0),
                require_consecutive=loss_dict.get('require_consecutive', True),
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        elif resolved_metric_name == 'ks_diagonal_autograd_derivative_mae':
            loss_dict['metric'] = KSDiagonalAutogradDerivativeMAELoss(
                projection=loss_dict.get('projection', 'aims_inverse'),
                kpoint_index=loss_dict.get('kpoint_index', 0),
                component=loss_dict.get('component', 'complex'),
                target_scale=loss_dict.get('target_scale', 1.0),
                create_graph=loss_dict.get('create_graph', True),
            )
        elif resolved_metric_name == 'weighted_ks_diagonal_autograd_derivative_mae':
            loss_dict['metric'] = WeightedKSDiagonalAutogradDerivativeMAELoss(
                projection=loss_dict.get('projection', 'aims_inverse'),
                kpoint_index=loss_dict.get('kpoint_index', 0),
                component=loss_dict.get('component', 'complex'),
                target_scale=loss_dict.get('target_scale', 1.0),
                create_graph=loss_dict.get('create_graph', True),
                frequency_weights=loss_dict.get('frequency_weights'),
            )
        else:
            raise ValueError(f"This metric function is not supported: {resolved_metric_name}")
        parsed_losses.append(loss_dict)
    return parsed_losses
