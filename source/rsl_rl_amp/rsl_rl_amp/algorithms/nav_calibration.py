"""Training-only initialization by function distillation on successful camera observations."""
import torch

from che_lab.core.x2_nav import BODY_DIM, STATE_DIM
from rsl_rl_amp.modules.nav_gtrxl import GoalVisualStudent, RobustStudent


def reference_samples(sequence, lengths, limit=12):
    """First valid delivery of each accepted first episode, including delayed starts."""
    valid = sequence.stamp >= 0
    valid &= torch.arange(len(valid), device=lengths.device)[:, None] < lengths
    ids = torch.where(valid.any(0))[0][:limit]
    if not len(ids):
        raise ValueError("Expected at least one accepted camera stream")
    times = valid[:, ids].long().argmax(0)
    images = torch.stack([sequence.frames[t][i] for t, i in zip(times.tolist(), ids.tolist())])
    return ids, sequence.state[times, ids], images


def ridge(x, y, penalty):
    """Small regularized least-squares problems, including a batch per spline knot."""
    a = x.double()
    at = a.transpose(-1, -2)
    eye = torch.eye(x.shape[-1], device=x.device, dtype=a.dtype)
    return torch.linalg.solve(at @ a + penalty * eye, at @ y.double()).to(x)


def _readout(expert, obs, memory):
    # Capture the neural bottleneck and the final joint corrections. These are
    # supervision targets only, never extra observations for the student.
    hidden, raw = [], []
    before = expert.actor[1].register_forward_pre_hook(lambda m, args: hidden.append(args[0]))
    after = expert.actor[-1].register_forward_hook(lambda m, args, output: raw.append(output))
    try:
        action, _, _ = expert(obs, None, None, memory)
    finally:
        before.remove()
        after.remove()
    body = torch.nn.functional.linear(obs[:, :BODY_DIM], expert.actor[0].weight[:, :BODY_DIM],
                                      expert.actor[0].bias)
    adapt = expert.adaptation(torch.cat((obs[:, :STATE_DIM], memory.feature), 1))
    return hidden[0] - body - .02 * adapt, action - raw[0]


def _sample(model, expert, memory, initial, grid, perturbations):
    # Probe a neighborhood of lateral offsets, headings and inertial readings
    # at the same sensor history. No time, route index or obstacle labels.
    n = len(perturbations)
    count = len(grid) * n
    reference = model.goal_frame(initial)
    angle = torch.atan2(reference[:, 2], reference[:, 1])
    cross, yaw, tilt, rate = perturbations.unbind(1)
    x = grid[:, None] * yaw.cos() + cross * yaw.sin()
    y = cross * yaw.cos() - grid[:, None] * yaw.sin()
    dist = torch.hypot(x, y)
    obs = initial.expand(count, -1).clone()
    obs[:, 94:97] = torch.stack((dist, x/dist.clamp_min(1e-7), y/dist.clamp_min(1e-7)), 2).reshape(-1, 3)
    obs[:, 101:103] = torch.stack(((yaw+angle).sin(), (yaw+angle).cos()-1.), 1).repeat(len(grid), 1)
    obs[:, 3], obs[:, 1] = tilt.repeat(len(grid)), rate.repeat(len(grid)) * .25
    expanded = memory._replace(feature=memory.feature.expand(count, -1),
                               landmark=memory.landmark.expand(count, -1))
    hidden, action = _readout(expert, obs, expanded)
    features = model.inputs(obs, reference.expand(count, -1))[-1].view(len(grid), n, -1)
    pose = ridge(features[:, :, :model.directions], hidden.view(len(grid), n, -1), 3.e-4)
    # Inertial residuals are independent of the choice of lateral direction.
    imu = ridge(features[:, :, model.directions:], action.view(len(grid), n, -1), 1.e-4)
    weights = obs.new_zeros(len(grid), features.shape[2], 285)
    weights[:, :model.directions, :256] = pose
    weights[:, model.directions:, 256:] = imu
    return weights


@torch.no_grad()
def fit_reference(expert, states, images, seed=43):
    """Initialize a fully trainable goal-visual policy. Each pair is one real first frame."""
    if not isinstance(expert, RobustStudent) or not len(states) or len(states) != len(images):
        raise ValueError("Expected matching initial states and images from a mixed navigation expert")
    if not torch.isfinite(states).all() or not torch.isfinite(images).all():
        raise ValueError("Expected finite calibration observations")
    device = states.device
    model = GoalVisualStudent().to(device)
    model.encoder.load_state_dict(expert.encoder.state_dict())
    model.layers.load_state_dict(expert.layers.state_dict())
    for dst, src in ((model.fuse, expert.fuse), (model.navigation, expert.adaptation)):
        dst.weight.zero_()
        dst.weight[:, :STATE_DIM] = src.weight[:, :STATE_DIM]
        dst.weight[:, STATE_DIM+2:] = src.weight[:, STATE_DIM:]
    model.fuse.bias.copy_(expert.fuse.bias)
    model.actor[0].weight.copy_(expert.actor[0].weight[:, :BODY_DIM])
    model.actor[0].bias.copy_(expert.actor[0].bias)
    model.actor[2:].load_state_dict(expert.actor[2:].state_dict())
    g = torch.Generator(device=device).manual_seed(seed)
    noise = torch.rand(160, 4, generator=g, device=device) * 2. - 1.
    noise[:, :2] *= noise.new_tensor([.52, .42])
    noise[:, 2] = .15 + .35 * noise[:, 2]
    noise[:, 3] *= 1.5
    angles = torch.rand(model.inertial, generator=g, device=device) * 6.283185
    model.imu.weight.copy_(torch.stack((angles.cos()*4., angles.sin()), 1))
    model.imu.bias.uniform_(-1., 1., generator=g)
    knots = model.knots
    first = states[:1].clone()
    first[:, 95:97] = first.new_tensor([1., 0.])
    first[:, 101:103] = 0.
    base = _sample(model, expert, expert.initial(1), first, knots, noise)
    # Estimate the effect of the camera by paired queries with identical pose
    # and goal. Factor the fitted map into a compact sensor token and a decoder.
    _, _, memory = expert(states, images, torch.zeros(len(states), device=device, dtype=torch.long),
                          expert.initial(len(states)))
    differences = []
    for i, state in enumerate(states.split(1)):
        grid = state[0, 94] - knots
        observed = memory.select(slice(i, i+1))
        blank = expert.initial(1)
        blank.landmark[:, 2] = observed.landmark[:, 2]
        differences.append(_sample(model, expert, observed, state, grid, noise)
                           - _sample(model, expert, blank, state, grid, noise))
    responses = torch.stack(differences).flatten(1)
    gram = responses @ responses.T
    left = torch.linalg.eigh(gram.double()).eigenvectors[:, -model.channels:].float()
    projection = ridge(images.mean(-1).flatten(1), left, .01)
    model.scene.weight.zero_()
    model.scene.weight[:left.shape[1]].copy_(projection.T)
    spatial = base.new_zeros(model.channels, *base.shape)
    spatial[:left.shape[1]] = (left.T @ responses).view(-1, *base.shape)
    all_weights = torch.cat((base[None], spatial), 0)
    matrix = all_weights.flatten(0, 2).double()
    decoder = torch.linalg.eigh(matrix.T @ matrix).eigenvectors[:, -model.rank:].float()
    model.decode.weight.copy_(decoder)
    coeff = (all_weights @ decoder).transpose(-1, -2).flatten(2)
    model.goal.weight.copy_(coeff[0].T)
    model.visual.weight.copy_(coeff[1:].transpose(0, 1).flatten(1).T)
    return model


def _denoise_scene(model, images, seed):
    """Fit the original scene embedding on paired clean and damaged frames."""
    g = torch.Generator(device=images.device).manual_seed(seed)
    clean = images.mean(-1).flatten(1)
    targets = model.scene(clean)
    repeats, anchors = 64, 16
    shape = (repeats, len(images), *images.shape[-2:])
    holes = torch.rand(repeats, 1, 1, 1, 1, device=images.device, generator=g) * .08
    valid = torch.rand(*shape[:2], 1, *shape[2:], device=images.device, generator=g) >= holes
    noise = torch.randn(*shape, device=images.device, generator=g) * .004
    perturbed = images * valid
    perturbed[:, :, 0] += perturbed[:, :, 1] * noise
    noisy = perturbed.mean(-1).flatten(0, 1).flatten(1)
    x = torch.cat((clean.repeat(anchors, 1), noisy))
    error = targets.repeat(anchors + repeats, 1) - model.scene(x)
    model.scene.weight.add_(ridge(x, error, .01).T)
    return dict(noisy_rmse_before=error[anchors*len(images):].square().mean().sqrt().item(),
                noisy_rmse_after=(targets.repeat(repeats, 1) - model.scene(noisy)).square().mean().sqrt().item(),
                clean_rmse_after=(targets - model.scene(clean)).square().mean().sqrt().item())


@torch.no_grad()
def calibrate_balance(model, teacher, images, seed=43):
    """Offline weight calibration for the initial goal-visual student, once before PPO."""
    if not isinstance(model, GoalVisualStudent):
        raise ValueError("Expected a GoalVisualStudent")
    if (images.ndim != 4 or images.shape[1:] != (2, 48, 64) or not len(images)
            or not torch.isfinite(images).all() or not images[:, 1].flatten(1).any(1).all()):
        raise ValueError("Expected valid paired depth and mask observations")
    # Identify the Posture-v2 directions in the low-rank decoder jointly, since
    # the teacher's speed, height, posture and steering directions are not orthogonal.
    w = teacher[0].weight
    axes = torch.stack((w[:, 7], w[:, 10] - 10*w[:, 101], w[:, 12] - w[:, 11],
                        w[:, 8], w[:, 9], w[:, 102], w[:, 103]), 1)
    decoder = model.decode.weight
    coordinates = torch.linalg.pinv(axes) @ decoder[:256]
    # One fixed update for every surface. No contact flags, obstacle positions,
    # push schedule, time or additional commands are inputs to the deployed actor.
    speed, height, ankle_gain = -.095, .034, 1.95
    decoder[:256] += (speed*axes[:, 0] + height*axes[:, 1])[:, None] * coordinates[2]
    decoder[[256 + 4, 256 + 10]] *= ankle_gain
    # Resample the learned visual projection, leaving the goal and stop bases intact.
    width, pivot = .58, 1.49
    knots = (model.knots - pivot) / width + pivot
    model.visual.weight.copy_(model.visual.weight @ model.basis(knots).T)
    diagnostics = _denoise_scene(model, images, seed)
    return dict(speed_delta=speed, height_delta=height, ankle_gain=ankle_gain,
                spatial_scale=width, pivot_m=pivot, seed=seed, **diagnostics)
