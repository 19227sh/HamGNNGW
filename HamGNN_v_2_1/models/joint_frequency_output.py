"""Opt-in joint dynamic self-energy output using the existing AO/E3 machinery."""
import torch
from types import SimpleNamespace


def forward_joint_frequency(output, data, representation):
    node_attr, edge_attr = representation['node_attr'], representation['edge_attr']
    src, dst = data.edge_index
    # Local reverse-edge indices must be offset once after PyG batching.
    edge_counts = torch.bincount(data.batch[src], minlength=data.node_counts.numel())
    edge_offsets = torch.cumsum(edge_counts, 0) - edge_counts
    inverse_edges = data.inv_edge_idx + edge_offsets[data.batch[src]]
    graph_w = output._extract_graph_frequency(data, node_attr.dtype, node_attr.device)
    if graph_w.numel() != data.node_counts.numel():
        raise ValueError("Joint mode requires one data.w value per graph.")
    if not torch.isfinite(graph_w).all():
        raise ValueError("Joint mode requires finite imaginary frequencies.")
    node_w, edge_w = graph_w[data.batch], graph_w[data.batch[src]]
    dimensions = output.hamiltonian_irreps_dimensions.tolist()
    result = {}

    def to_ao(onsite, offsite):
        onsite = output.reorder_matrix(output.merge_tensor_components(torch.split(onsite, dimensions, dim=-1)))
        offsite = output.reorder_matrix(output.merge_tensor_components(torch.split(offsite, dimensions, dim=-1)))
        # Both parts of a time-reversal invariant self-energy have symmetric
        # AO blocks. The imaginary branch is not the SOC antisymmetric branch.
        onsite = output.symmetrize_onsite_hamiltonian(onsite)
        offsite = output.symmetrize_offsite_hamiltonian(offsite, inverse_edges)
        return output.apply_orbital_masks_to_hamiltonians(onsite, offsite, data)

    for channel in ('real', 'imag'):
        suffix = '' if channel == 'real' else '_imag'
        onsite_head = getattr(output, 'onsite_hamiltonian_network' + suffix)
        offsite_head = getattr(output, 'offsite_hamiltonian_network' + suffix)
        onsite_scale = getattr(output, 'onsite_hamiltonian_rescale' + suffix)
        offsite_scale = getattr(output, 'offsite_hamiltonian_rescale' + suffix)
        kind = 'spectral_%s_kernel' % channel
        onsite_norm, onsite_deriv_norm = output._apply_frequency_basis_to_coefficients(onsite_head(node_attr), node_w, kind)
        offsite_norm, offsite_deriv_norm = output._apply_frequency_basis_to_coefficients(offsite_head(edge_attr), edge_w, kind)

        def scale(onsite, offsite):
            # Dynamic-only mode: no frequency-independent rescale shift.
            if onsite_scale is not None:
                onsite = onsite_scale.scale_only(onsite, data.z)
                offsite = offsite_scale.scale_only(offsite, data.z[src], data.z[dst])
            return onsite, offsite

        onsite, offsite = to_ao(*scale(onsite_norm, offsite_norm))
        result['hamiltonian_' + channel] = output.concatenate_hamiltonians_by_crystal(data, onsite, offsite)
        result['self_energy_' + channel] = result['hamiltonian_' + channel]
        result['onsite_hamiltonian_' + channel] = onsite
        result['offsite_hamiltonian_' + channel] = offsite
        result['onsite_hamiltonian_spherical_norm_' + channel] = onsite_norm
        result['offsite_hamiltonian_spherical_norm_' + channel] = offsite_norm
        hon, hoff = 'SEon_' + channel, 'SEoff_' + channel
        if (hon in data) != (hoff in data):
            raise ValueError("Joint targets require both %s and %s." % (hon, hoff))
        if hon in data:
            data['hamiltonian_' + channel] = output.concatenate_hamiltonians_by_crystal(data, data[hon], data[hoff])
            data['self_energy_' + channel] = data['hamiltonian_' + channel]
            target_on = output.expand_tensor_components(data[hon], matrix_is_reordered=True)
            target_off = output.expand_tensor_components(data[hoff], matrix_is_reordered=True)
            if onsite_scale is not None:
                target_on = onsite_scale.inverse_scale_only(target_on, data.z)
                target_off = offsite_scale.inverse_scale_only(target_off, data.z[src], data.z[dst])
            result['onsite_hamiltonian_spherical_norm_target_' + channel] = target_on
            result['offsite_hamiltonian_spherical_norm_target_' + channel] = target_off
        if output.freq_basis_output_derivative:
            onsite_d, offsite_d = to_ao(*scale(onsite_deriv_norm, offsite_deriv_norm))
            result['hamiltonian_deriv_' + channel] = output.concatenate_hamiltonians_by_crystal(data, onsite_d, offsite_d)
            result['onsite_hamiltonian_deriv_' + channel] = onsite_d
            result['offsite_hamiltonian_deriv_' + channel] = offsite_d
    if output.calculate_sparsity:
        # The existing helper only checks presence of Hon/Hoff for row counts.
        geometry = SimpleNamespace(z=data.z, edge_index=data.edge_index,
                                   Hon=result['onsite_hamiltonian_real'],
                                   Hoff=result['offsite_hamiltonian_real'])
        result['sparsity_ratio'] = output.calculate_sparsity_ratio(geometry)
    if output.get_nonzero_mask_tensor:
        result['mask'] = output.build_interaction_masks(data)
    return result
