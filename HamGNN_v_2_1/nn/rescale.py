from typing import Any, Dict, Optional, Tuple

import torch
from e3nn import o3
from torch import nn


def _to_tensor(value: Any, name: str) -> torch.Tensor:
    if value is None:
        raise ValueError(f"Missing required tensor-like stats field: {name}")
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return torch.as_tensor(value)


def _stats_value(stats: Dict[str, Any], key: str, default: Any = None) -> Any:
    if key in stats:
        return stats[key]
    metadata = stats.get("metadata")
    if isinstance(metadata, dict) and key in metadata:
        return metadata[key]
    return default


def _check_optional_metadata(
    stats: Dict[str, Any],
    irreps: o3.Irreps,
    add_H0: bool,
    ham_type: str,
    nao_max: int,
) -> None:
    stats_add_H0 = _stats_value(stats, "add_H0")
    if stats_add_H0 is not None and bool(stats_add_H0) != bool(add_H0):
        raise ValueError(
            "Hamiltonian rescale stats were computed with a different add_H0 "
            f"setting: stats add_H0={stats_add_H0}, config add_H0={add_H0}."
        )

    stats_target = _stats_value(stats, "target")
    if not add_H0 and stats_target is not None:
        allowed_targets = {"full_hamiltonian", "full", "hamiltonian", "H"}
        if str(stats_target).lower() not in {target.lower() for target in allowed_targets}:
            raise ValueError(
                "For add_H0=False, hamiltonian stats must describe the full "
                f"Hamiltonian target, got target={stats_target!r}."
            )

    stats_ham_type = _stats_value(stats, "ham_type")
    if stats_ham_type is not None and str(stats_ham_type).lower() != str(ham_type).lower():
        raise ValueError(
            f"Hamiltonian rescale stats ham_type={stats_ham_type!r} does not "
            f"match config ham_type={ham_type!r}."
        )

    stats_nao_max = _stats_value(stats, "nao_max")
    if stats_nao_max is not None and int(stats_nao_max) != int(nao_max):
        raise ValueError(
            f"Hamiltonian rescale stats nao_max={stats_nao_max} does not match "
            f"config nao_max={nao_max}."
        )

    stats_irreps = _stats_value(stats, "irreps")
    if stats_irreps is not None and str(o3.Irreps(stats_irreps)) != str(irreps):
        raise ValueError(
            f"Hamiltonian rescale stats irreps={stats_irreps!r} does not match "
            f"model irreps={str(irreps)!r}."
        )


class E3TypeScaleShift(nn.Module):
    """Type-wise de-normalization in spherical-component space.

    Each irrep entry is scaled by a scalar. Only scalar irreps (L=0) receive a
    shift, which keeps the operation equivariant before AO matrix merging.
    """

    def __init__(
        self,
        irreps: o3.Irreps,
        scales: torch.Tensor,
        shifts: Optional[torch.Tensor] = None,
        name: str = "hamiltonian",
    ) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.name = name
        self.irrep_slices = self.irreps.slices()
        self.scalar_irrep_indices = [
            idx for idx, (_, irrep) in enumerate(self.irreps) if irrep.l == 0
        ]

        scales = scales.to(dtype=torch.get_default_dtype())
        if scales.ndim != 2:
            raise ValueError(
                f"{name} scales must have shape [num_types, num_irreps], "
                f"got {tuple(scales.shape)}."
            )
        if scales.shape[-1] != len(self.irreps):
            raise ValueError(
                f"{name} scales last dimension must be {len(self.irreps)} "
                f"for irreps={self.irreps}, got {scales.shape[-1]}."
            )
        self.register_buffer("scales", scales)

        self.shift_mode = "none"
        if shifts is None:
            self.shifts = None
        else:
            shifts = shifts.to(dtype=torch.get_default_dtype())
            if shifts.ndim != 2:
                raise ValueError(
                    f"{name} shifts must have shape [num_types, num_scalars] "
                    f"or [num_types, num_irreps], got {tuple(shifts.shape)}."
                )
            if shifts.shape[-1] == len(self.scalar_irrep_indices):
                self.shift_mode = "scalar"
            elif shifts.shape[-1] == len(self.irreps):
                self.shift_mode = "irrep"
            else:
                raise ValueError(
                    f"{name} shifts last dimension must be either "
                    f"{len(self.scalar_irrep_indices)} scalar entries or "
                    f"{len(self.irreps)} irrep entries, got {shifts.shape[-1]}."
                )
            self.register_buffer("shifts", shifts)

    def _validate_type_index(self, type_index: torch.Tensor) -> torch.Tensor:
        type_index = type_index.to(dtype=torch.long, device=self.scales.device)
        if type_index.numel() == 0:
            return type_index

        invalid = (type_index < 0) | (type_index >= self.scales.shape[0])
        if torch.any(invalid):
            bad_type = int(type_index[invalid][0].detach().cpu().item())
            raise ValueError(
                f"{self.name} rescale type index {bad_type} is outside the "
                f"stats table range [0, {self.scales.shape[0] - 1}]."
            )
        return type_index

    def forward(self, x: torch.Tensor, type_index: torch.Tensor) -> torch.Tensor:
        type_index = self._validate_type_index(type_index)
        selected_scales = self.scales[type_index].to(dtype=x.dtype, device=x.device)
        y = x.clone()

        for ir_idx, ir_slice in enumerate(self.irrep_slices):
            y[:, ir_slice] = y[:, ir_slice] * selected_scales[:, ir_idx].unsqueeze(-1)

        if self.shifts is None:
            return y

        selected_shifts = self.shifts[type_index].to(dtype=x.dtype, device=x.device)
        scalar_slot = 0
        for ir_idx, ir_slice in enumerate(self.irrep_slices):
            _, irrep = self.irreps[ir_idx]
            if irrep.l != 0:
                continue

            if self.shift_mode == "scalar":
                shift = selected_shifts[:, scalar_slot]
                scalar_slot += 1
            else:
                shift = selected_shifts[:, ir_idx]
            y[:, ir_slice] = y[:, ir_slice] + shift.unsqueeze(-1)

        return y

    def scale_only(self, x: torch.Tensor, type_index: torch.Tensor) -> torch.Tensor:
        """Apply only the equivariant per-irrep scales, without scalar shifts."""
        type_index = self._validate_type_index(type_index)
        selected_scales = self.scales[type_index].to(dtype=x.dtype, device=x.device)
        y = x.clone()

        for ir_idx, ir_slice in enumerate(self.irrep_slices):
            y[:, ir_slice] = y[:, ir_slice] * selected_scales[:, ir_idx].unsqueeze(-1)

        return y

    def inverse_scale_only(self, y: torch.Tensor, type_index: torch.Tensor) -> torch.Tensor:
        type_index = self._validate_type_index(type_index)
        scales = self.scales[type_index].to(dtype=y.dtype, device=y.device)
        x = y.clone()
        for i, block in enumerate(self.irrep_slices):
            x[:, block] = x[:, block] / scales[:, i].unsqueeze(-1)
        return x

    def inverse(self, y: torch.Tensor, type_index: torch.Tensor) -> torch.Tensor:
        """Map physical spherical components back to normalized components."""
        type_index = self._validate_type_index(type_index)
        selected_scales = self.scales[type_index].to(dtype=y.dtype, device=y.device)
        x = y.clone()

        if self.shifts is not None:
            selected_shifts = self.shifts[type_index].to(dtype=y.dtype, device=y.device)
            scalar_slot = 0
            for ir_idx, ir_slice in enumerate(self.irrep_slices):
                _, irrep = self.irreps[ir_idx]
                if irrep.l != 0:
                    continue

                if self.shift_mode == "scalar":
                    shift = selected_shifts[:, scalar_slot]
                    scalar_slot += 1
                else:
                    shift = selected_shifts[:, ir_idx]
                x[:, ir_slice] = x[:, ir_slice] - shift.unsqueeze(-1)

        for ir_idx, ir_slice in enumerate(self.irrep_slices):
            x[:, ir_slice] = x[:, ir_slice] / selected_scales[:, ir_idx].unsqueeze(-1)

        return x


class E3PerSpeciesScaleShift(nn.Module):
    def __init__(
        self,
        irreps: o3.Irreps,
        scales: torch.Tensor,
        shifts: Optional[torch.Tensor] = None,
        name: str = "onsite_hamiltonian",
    ) -> None:
        super().__init__()
        self.rescale = E3TypeScaleShift(irreps, scales, shifts, name=name)

    def forward(self, x: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        return self.rescale(x, atomic_numbers)

    def scale_only(self, x: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        return self.rescale.scale_only(x, atomic_numbers)

    def inverse_scale_only(self, x: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        return self.rescale.inverse_scale_only(x, atomic_numbers)

    def inverse(self, x: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        return self.rescale.inverse(x, atomic_numbers)


class E3PerEdgeSpeciesScaleShift(nn.Module):
    def __init__(
        self,
        irreps: o3.Irreps,
        scales: torch.Tensor,
        shifts: Optional[torch.Tensor] = None,
        name: str = "offsite_hamiltonian",
    ) -> None:
        super().__init__()
        if scales.ndim != 3:
            raise ValueError(
                f"{name} scales must have shape [num_source_types, "
                f"num_target_types, num_irreps], got {tuple(scales.shape)}."
            )

        self.num_source_types = scales.shape[0]
        self.num_target_types = scales.shape[1]
        flat_scales = scales.reshape(-1, scales.shape[-1])

        flat_shifts = None
        if shifts is not None:
            if shifts.ndim != 3:
                raise ValueError(
                    f"{name} shifts must have shape [num_source_types, "
                    f"num_target_types, num_scalars], got {tuple(shifts.shape)}."
                )
            if shifts.shape[:2] != scales.shape[:2]:
                raise ValueError(
                    f"{name} shifts pair dimensions {tuple(shifts.shape[:2])} "
                    f"do not match scales pair dimensions {tuple(scales.shape[:2])}."
                )
            flat_shifts = shifts.reshape(-1, shifts.shape[-1])

        self.rescale = E3TypeScaleShift(irreps, flat_scales, flat_shifts, name=name)

    def _pair_index(
        self,
        source_atomic_numbers: torch.Tensor,
        target_atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        source_atomic_numbers = source_atomic_numbers.to(dtype=torch.long)
        target_atomic_numbers = target_atomic_numbers.to(dtype=torch.long)

        if source_atomic_numbers.numel() > 0:
            invalid_source = (
                (source_atomic_numbers < 0)
                | (source_atomic_numbers >= self.num_source_types)
            )
            invalid_target = (
                (target_atomic_numbers < 0)
                | (target_atomic_numbers >= self.num_target_types)
            )
            if torch.any(invalid_source) or torch.any(invalid_target):
                bad_source = int(source_atomic_numbers[(invalid_source | invalid_target)][0].detach().cpu().item())
                bad_target = int(target_atomic_numbers[(invalid_source | invalid_target)][0].detach().cpu().item())
                raise ValueError(
                    f"offsite_hamiltonian rescale pair ({bad_source}, {bad_target}) "
                    "is outside the stats table range."
                )

        return source_atomic_numbers * self.num_target_types + target_atomic_numbers

    def forward(
        self,
        x: torch.Tensor,
        source_atomic_numbers: torch.Tensor,
        target_atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        pair_index = self._pair_index(source_atomic_numbers, target_atomic_numbers)
        return self.rescale(x, pair_index)

    def scale_only(
        self,
        x: torch.Tensor,
        source_atomic_numbers: torch.Tensor,
        target_atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        pair_index = self._pair_index(source_atomic_numbers, target_atomic_numbers)
        return self.rescale.scale_only(x, pair_index)

    def inverse_scale_only(self, x, source_atomic_numbers, target_atomic_numbers):
        pair_index = self._pair_index(source_atomic_numbers, target_atomic_numbers)
        return self.rescale.inverse_scale_only(x, pair_index)

    def inverse(
        self,
        x: torch.Tensor,
        source_atomic_numbers: torch.Tensor,
        target_atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        pair_index = self._pair_index(source_atomic_numbers, target_atomic_numbers)
        return self.rescale.inverse(x, pair_index)


def build_hamiltonian_rescalers(
    stats_path: str,
    irreps: o3.Irreps,
    add_H0: bool,
    ham_type: str,
    nao_max: int,
) -> Tuple[E3PerSpeciesScaleShift, E3PerEdgeSpeciesScaleShift, Dict[str, Any]]:
    try:
        stats = torch.load(stats_path, map_location="cpu", weights_only=True)
    except TypeError:
        stats = torch.load(stats_path, map_location="cpu")
    if not isinstance(stats, dict):
        raise ValueError("Hamiltonian rescale stats file must contain a dictionary.")

    irreps = o3.Irreps(irreps)
    _check_optional_metadata(
        stats=stats,
        irreps=irreps,
        add_H0=add_H0,
        ham_type=ham_type,
        nao_max=nao_max,
    )

    if "onsite" not in stats or "offsite" not in stats:
        raise ValueError("Hamiltonian rescale stats must contain onsite and offsite sections.")

    onsite_stats = stats["onsite"]
    offsite_stats = stats["offsite"]

    onsite = E3PerSpeciesScaleShift(
        irreps=irreps,
        scales=_to_tensor(onsite_stats.get("scales"), "onsite.scales"),
        shifts=None if onsite_stats.get("shifts") is None else _to_tensor(onsite_stats.get("shifts"), "onsite.shifts"),
        name="onsite_hamiltonian",
    )
    offsite = E3PerEdgeSpeciesScaleShift(
        irreps=irreps,
        scales=_to_tensor(offsite_stats.get("scales"), "offsite.scales"),
        shifts=None if offsite_stats.get("shifts") is None else _to_tensor(offsite_stats.get("shifts"), "offsite.shifts"),
        name="offsite_hamiltonian",
    )

    metadata = stats.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return onsite, offsite, metadata
