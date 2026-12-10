"""Resolve a fixed pole grid once; imaginary samples set a heuristic range only."""
import json
import math
from pathlib import Path


def positive_frequency_grid(values):
    values = [float(v) for v in values]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Frequency samples must be nonempty and finite.")
    grid = sorted(set(abs(v) for v in values if v != 0.0))
    if not grid:
        raise ValueError("At least one nonzero imaginary frequency is required.")
    return grid


def resolve_pole_range(values, method='half_log_step', factor=2.0,
                       floor=None, ceiling=None):
    grid = positive_frequency_grid(values)
    if method == 'half_log_step':
        if len(grid) < 2:
            raise ValueError("half_log_step requires two distinct nonzero frequencies; use factor for a singleton.")
        lower = grid[0] / math.sqrt(grid[1] / grid[0])
        upper = grid[-1] * math.sqrt(grid[-1] / grid[-2])
    elif method == 'factor':
        factor = float(factor)
        if not math.isfinite(factor) or factor <= 1:
            raise ValueError("freq_basis_range_factor must be finite and greater than 1.")
        lower, upper = grid[0] / factor, grid[-1] * factor
    else:
        raise ValueError("freq_basis_range_method must be half_log_step or factor.")
    raw = [lower, upper]
    for name, value in [('floor', floor), ('ceiling', ceiling)]:
        if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
            raise ValueError("Pole range %s must be finite and positive." % name)
    if floor is not None:
        lower = max(lower, float(floor))
    if ceiling is not None:
        upper = min(upper, float(ceiling))
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
        raise ValueError("Invalid pole range after applying limits: %s, %s" % (lower, upper))
    return lower, upper, dict(method=method, frequency_points=grid,
                             unclipped_range=raw, clipped=raw != [lower, upper],
                             floor=floor, ceiling=ceiling)


def read_frequency_points(path):
    """Read a JSON list (or frequency_points/omega object) or one-column text."""
    path = Path(path)
    content = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.json':
        values = json.loads(content)
        if isinstance(values, dict):
            values = values.get('frequency_points', values.get('omega'))
        if values is None:
            raise ValueError("JSON needs a frequency_points or omega array.")
        return values
    return [float(word) for line in content.splitlines()
            for word in line.split('#', 1)[0].replace(',', ' ').split()]


def configure_frequency_basis(config, data_module=None):
    """Called before model construction. Never estimate ranges from evaluation data."""
    import torch
    params = config.output_nets.HamGNN_out
    if not params.freq_basis_enabled:
        if params.freq_basis_joint_real_imag:
            raise ValueError("Joint real/imag mode requires freq_basis_enabled=True.")
        return
    if params.freq_basis_joint_real_imag:
        if config.representation_nets.HamGNN_pre.use_omega_embedding:
            raise ValueError("Joint fixed-pole mode requires use_omega_embedding=False.")
        if getattr(config.setup, 'num_frequency_heads', 0):
            raise ValueError("Joint mode requires num_frequency_heads=0.")
    mode = params.freq_basis_range_mode.lower()
    if mode not in ('manual', 'auto'):
        raise ValueError("freq_basis_range_mode must be manual or auto.")
    params.freq_basis_num = int(params.freq_basis_num)
    params.freq_basis_eps_min = float(params.freq_basis_eps_min)
    params.freq_basis_eps_max = float(params.freq_basis_eps_max)
    checkpoint = (config.setup.stage == 'test' or config.setup.resume or
                  config.setup.load_from_checkpoint)
    metadata = dict(mode=mode)
    if checkpoint:
        # The saved buffer is authoritative, even if the new config says auto.
        try:
            saved = torch.load(config.setup.checkpoint_path, map_location='cpu', weights_only=False)
        except TypeError:
            saved = torch.load(config.setup.checkpoint_path, map_location='cpu')
        eps = saved['state_dict'].get('output_module.freq_basis_eps')
        if eps is None or eps.numel() != params.freq_basis_num:
            raise ValueError("Checkpoint pole count differs from freq_basis_num.")
        grid = eps.detach().cpu().double().tolist()
        if not all(math.isfinite(x) and x > 0 for x in grid):
            raise ValueError("Checkpoint has invalid poles.")
        if len(grid) == 1:
            # Legacy one-pole grids still need a valid constructor range; the
            # exact buffer below remains authoritative.
            params.freq_basis_eps_min, params.freq_basis_eps_max = grid[0], grid[0] * 2
        else:
            params.freq_basis_eps_min, params.freq_basis_eps_max = grid[0], grid[-1]
        metadata = dict(saved.get('frequency_basis_metadata', {}))
        if 'joint_real_imag' in metadata and bool(metadata['joint_real_imag']) != params.freq_basis_joint_real_imag:
            raise ValueError("Checkpoint joint/separate mode differs from configuration.")
        metadata.update(source='checkpoint', checkpoint=str(config.setup.checkpoint_path), poles=grid)
    elif mode == 'auto':
        points, path = params.freq_basis_frequency_points, params.freq_basis_frequency_file
        if points is not None and path is not None:
            raise ValueError("Supply frequency_points or frequency_file, not both.")
        if points is not None:
            source = 'config_frequency_points'
        elif path is not None:
            points, source = read_frequency_points(path), str(path)
        else:
            if data_module is None or config.setup.stage != 'fit':
                raise ValueError("Auto range needs supplied frequencies or a training split.")
            # Existing split is fixed before collecting train_data.w. Validation/test
            # targets and frequencies are never inspected for this estimate.
            data_module.setup('fit')
            data_module._frequency_basis_split_prepared = True
            points = []
            dataset = data_module.train_data
            for i in range(len(dataset)):
                graph = dataset[i]
                w = graph['w']
                points.extend(torch.as_tensor(w).reshape(-1).tolist())
            source = 'train_split_only'
        lower, upper, metadata = resolve_pole_range(
            points, params.freq_basis_range_method, params.freq_basis_range_factor,
            params.freq_basis_range_floor, params.freq_basis_range_ceiling)
        params.freq_basis_eps_min, params.freq_basis_eps_max = lower, upper
        metadata.update(mode=mode, source=source)
    if not (math.isfinite(float(params.freq_basis_eps_min)) and
            math.isfinite(float(params.freq_basis_eps_max)) and
            0 < params.freq_basis_eps_min < params.freq_basis_eps_max):
        raise ValueError("Pole range must be finite and satisfy 0 < eps_min < eps_max.")
    metadata.update(eps_min=float(params.freq_basis_eps_min),
                    eps_max=float(params.freq_basis_eps_max),
                    num_poles=int(params.freq_basis_num),
                    spacing=params.freq_basis_spacing,
                    joint_real_imag=bool(params.freq_basis_joint_real_imag))
    params.freq_basis_range_metadata = metadata
    print('Resolved frequency basis:', metadata, flush=True)


def write_frequency_basis_record(output, directory):
    if not output.freq_basis_enabled:
        return
    record = dict(output.freq_basis_range_metadata)
    record['poles'] = output.freq_basis_eps.detach().cpu().double().tolist()
    record.update(eps_min=record['poles'][0], eps_max=record['poles'][-1],
                  num_poles=len(record['poles']), joint_real_imag=output.freq_basis_joint_real_imag)
    path = Path(directory) / 'frequency_basis_resolved.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding='utf-8')
