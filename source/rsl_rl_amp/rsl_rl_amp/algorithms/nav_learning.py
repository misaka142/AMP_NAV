"""Contiguous truncated BPTT for X2 demonstrations and on-policy PPO + temporal AMP."""
import torch
from torch.nn import functional as F

from che_lab.core.x2_nav import applied_action
from rsl_rl_amp.modules.nav_gtrxl import EndToEndStudent
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator, AMPHistory
from rsl_rl_amp.storage.nav_sequence import Recorder


def optimize(loss, optimizer, parameters, limit=1.):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
    optimizer.step()


def initialize_goal(model, states, labels, lengths, scale):
    """Warm-start on straight demonstrations, using only the accepted joint targets.

    Fit a small part of the first layer before joint image/sequence training.
    The bounded batch avoids storing a second copy of a long rollout on the GPU.
    """
    valid = torch.arange(len(states), device=states.device)[:, None] < lengths
    ids = valid.flatten().nonzero().flatten()
    if not len(ids):
        raise ValueError("No successful demonstrations for goal initialization")
    if len(ids) > 4096:
        ids = ids[torch.linspace(0, len(ids)-1, 4096, device=ids.device).long()]
    target = labels.flatten(0, 1)[ids]
    with torch.no_grad():
        fast, x = model.feedback_inputs(states.flatten(0, 1)[ids])
        hidden = model.actor[0](fast)
        if not (torch.isfinite(target).all() and torch.isfinite(hidden).all() and torch.isfinite(x).all()):
            raise ValueError("Nonfinite goal initialization data")
        layer = model.goal[0]
        centers = torch.linspace(x.min(), x.max(), layer.out_features, device=x.device)
        slope = (centers[1] - centers[0]).clamp_min(.01).reciprocal()
        layer.weight.fill_(slope)
        layer.bias.copy_(-centers * slope)
        features = model.goal[:2](x)
    projection = model.goal[-1]
    params = list(projection.parameters())
    optimizer = torch.optim.LBFGS(params, max_iter=60, line_search_fn="strong_wolfe")

    def error():
        pred = model.actor[1:](hidden + projection(features))
        return F.mse_loss(applied_action(pred, scale), target)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = error() + 1.e-4 * projection.weight.square().sum()
        loss.backward(inputs=params)
        return loss

    before = error().item()
    optimizer.step(closure)
    after = error().item()
    if not torch.isfinite(torch.tensor(after)):
        raise FloatingPointError("Nonfinite goal initialization loss")
    return dict(samples=len(ids), before=before, after=after)


PREVIEW_STEPS = 25  # half a second at 50 Hz
PREVIEW_WEIGHT = .1


def visual_preview(model, head, sequence, labels, lengths, steps):
    """Learn impending joint actions from pixels alone. Future samples are labels only."""
    times = [t for t in sequence.frames if t + PREVIEW_STEPS < len(labels)]
    if not times:
        return 0.
    ticks = torch.tensor(times, device=labels.device)
    stamps = sequence.stamp[ticks]
    fresh = (stamps >= 0) & ((ticks[:, None] == 0) | (stamps > sequence.stamp[(ticks-1).clamp_min(0)]))
    valid = fresh & (ticks[:, None] + PREVIEW_STEPS < lengths)
    count = valid.sum().clamp_min(1) * labels.shape[-1]
    total = labels.new_zeros(())
    for start in range(0, len(times), steps):
        chunk = slice(start, start+steps)
        mask = valid[chunk]
        frames = torch.stack([sequence.frames[t] for t in times[chunk]])[mask]
        if not len(frames):
            continue
        target = labels[ticks[chunk] + PREVIEW_STEPS][mask]
        loss = F.mse_loss(head(model.encoder(frames)), target, reduction="sum") / count
        (PREVIEW_WEIGHT * loss).backward()
        total += loss.detach()
    return total.item()


def imitate(model, optimizer, sequence, labels, lengths, scale, steps=50, *, preview=None):
    """Only accepted first episodes. Shuffle streams, never shuffle individual ticks."""
    ids = torch.where(lengths > 0)[0]
    if not len(ids):
        raise ValueError("No successful teacher demonstrations")
    ids = ids[torch.randperm(len(ids), device=ids.device)]
    memory = model.initial(len(ids))
    # The environments brake almost in sync. Updating after every chunk
    # overwrites early walking feedback with gradients from the final hold.
    optimizer.zero_grad(set_to_none=True)
    total = labels.new_zeros(())
    count = lengths[ids].sum() * labels.shape[-1]
    for start in range(0, int(lengths.max()), steps):
        end = min(start + steps, len(sequence.state))
        batch = sequence.slice(start, end, ids)
        mean, _, memory = batch.replay(model, memory)
        memory = memory.detach()
        mask = torch.arange(start, end, device=ids.device)[:, None] < lengths[ids]
        prediction = applied_action(mean.flatten(0, 1), scale).view_as(mean)
        loss = F.mse_loss(prediction[mask], labels[start:end, ids][mask], reduction="sum") / count
        loss.backward()
        total += loss.detach()
    parameters = list(model.parameters())
    if preview is not None:
        future = visual_preview(model, preview, sequence, labels, lengths, steps)
        parameters.extend(preview.parameters())
    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()
    return total.item() if preview is None else (total.item(), future)


def gae(rewards, values, dones, bootstrap, gamma, lam):
    # Finite-horizon course. Both timeouts and falls are failures, with no bootstrap.
    tail = torch.zeros_like(bootstrap)
    result = torch.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        tail = rewards[t] - values[t] + gamma * (~dones[t]) * (bootstrap + lam * tail)
        result[t] = tail
        bootstrap = values[t]
    return result


def truth_weight(completed, horizon):
    """Number of rollouts already finished, including resumed estimator training."""
    if completed < 0 or horizon < 0:
        raise ValueError("Negative curriculum counter")
    return max(0., 1. - completed / horizon) if horizon else 0.


def policy_input(obs, weight):
    # This branch is never used in evaluation, deployment or zero-weight rollouts.
    if weight == 0.:
        return obs["policy"]
    if not 0. < weight <= 1.:
        raise ValueError("Invalid truth weight")
    mixed = obs["policy"].clone()
    for section in (slice(6, 7), slice(94, 100), slice(101, 103)):
        mixed[:, section] = torch.lerp(mixed[:, section], obs["oracle"][:, section], weight)
    return mixed


def bc_cap(completed, horizon):
    """Upper bound on the BC-to-policy gradient norm ratio, before joint clipping."""
    if completed < 0 or horizon <= 0:
        raise ValueError("Invalid BC progress")
    fraction = completed / horizon
    if fraction < .10:
        return .20 - fraction
    return max(0., (.30 - fraction) * .5)


def anchored_step(loss, imitation, actor, optimizer, limit, cap):
    """Accumulate BC only on policy weights, leaving the critic and std untouched."""
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = torch.autograd.grad(imitation, actor, allow_unused=True)
    pairs = [(p.grad, g) for p, g in zip(actor, grads) if p.grad is not None and g is not None]
    ppo, bc = zip(*pairs)
    policy_norm = torch.stack([x.norm() for x in ppo]).norm()
    bc_norm = torch.stack([x.norm() for x in bc]).norm()
    # Do not amplify numerical noise when the initial policy exactly matches a demo.
    weight = cap * (policy_norm / bc_norm.clamp_min(1.e-6)).clamp_max(1000.)
    for grad, extra in pairs:
        grad.add_(extra * weight)
    torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]],
                                   limit, error_if_nonfinite=True)
    optimizer.step()
    return weight * bc_norm / policy_norm.clamp_min(1.e-8)


def demo_indices(groups, success, end, ticks, per_kind):
    """Return frame and lane indices, restricted to the first successful clean episodes."""
    valid = success[None] & (ticks[:, None] < end[None])
    rows = []
    for kind in (3, 4):
        ids = (valid & (groups == kind)[None]).nonzero()
        if not len(ids):
            raise ValueError(f"No successful clean demonstrations for group {kind}")
        rows.append(ids[torch.randperm(len(ids), device=groups.device)[:per_kind]])
    return torch.cat(rows).unbind(1)


@torch.no_grad()
def collect_demos(env, model):
    """Sample deterministic actions from the starting policy. No privileged observations."""
    from che_lab.core.x2_nav import VISION_PERIOD
    obs, _ = env.reset()
    device = env.device
    groups = env.adaptive.group
    ids = torch.cat([(groups == k).nonzero().flatten()[:96] for k in (3, 4)])
    success = torch.zeros_like(ids, dtype=torch.bool)
    end = torch.zeros_like(ids)
    memory = model.initial(env.num_envs)
    records, ticks = [], []
    slot = 0
    for t in range(env.max_episode_length):
        delivery = (env.common_step_counter - env.cfg.depth_delay) % VISION_PERIOD == 0
        frame = obs["depth"] if delivery else None
        raw, _, updated = model(obs["policy"], frame, obs["stamp"], memory)
        command = applied_action(raw, env.active_action_scale)
        if delivery:
            if slot % 4 == 0 or slot == 1:
                # Store pre-frame history, so the sampled update trains the visual encoder too.
                ticks.append(t)
                records.append((obs["policy"][ids], frame[ids], obs["stamp"][ids],
                                command[ids], *memory.select(ids)))
            slot += 1
        obs, _, term, timeout, info = env.step(command)
        done = term | timeout
        memory = updated.reset(done)
        first = (end == 0) & done[ids]
        success |= first & info["nav"]["success"][ids]
        end[first] = t + 1
        if (t + 1) % 50 == 0 and (end > 0).all():
            break
    lanes = groups[ids]
    times, streams = demo_indices(lanes, success, end, end.new_tensor(ticks), 256)
    bank = [torch.stack(column)[times, streams] for column in zip(*records)]
    print(f"[nav/bc] clean successes beam={int((success & (lanes == 3)).sum())} "
          f"open={int((success & (lanes == 4)).sum())} anchors={len(times)}", flush=True)
    return bank


def demo_loss(model, bank, scale):
    from rsl_rl_amp.modules.nav_gtrxl import ReferenceMemory
    ids = torch.randint(len(bank[0]), (64,), device=bank[0].device)
    state, image, stamp, target, *history = [x[ids] for x in bank]
    mu, _, _ = model(state, image, stamp, ReferenceMemory(*history))
    return F.mse_loss(applied_action(mu, scale), target)



class AsymmetricValue(torch.nn.Module):
    """Training-only residual on top of the pretrained value baseline."""
    def __init__(self):
        super().__init__()
        self.residual = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.ELU(),
                                            torch.nn.Linear(64, 1))

    def forward(self, baseline, privileged):
        return baseline + self.residual(privileged).squeeze(-1)


class NavPPO:
    """Unroll once online, then replay from the same detached memory for every PPO epoch."""

    def __init__(self, env, model, bank, teacher, cfg, *, adaptive_state=None):
        self.env, self.model, self.bank = env, model, bank
        self.cfg = cfg
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg.algorithm.learning_rate)
        if bank.observation_dim != 261 or len(bank.motion_files) != 38:
            raise ValueError("Expected 38 V4 clips, three 87D AMP frames")
        self.disc = AMPDiscriminator(522, cfg.amp_reward_coef, cfg.amp_discr_hidden_dims,
                                     env.device, cfg.amp_task_reward_lerp)
        self.disc.load_state_dict(teacher["discriminator_state_dict"])
        self.disc_opt = torch.optim.Adam(self.disc.parameters(), lr=1e-4)
        norm = teacher["amp_normalizer"]
        self.mu = torch.as_tensor(norm.mean, dtype=torch.float32, device=env.device)
        self.sigma = torch.as_tensor(norm.var + norm.epsilon, dtype=torch.float32, device=env.device).sqrt()
        self.clip = norm.clip_obs
        self.adaptive = getattr(env, "adaptive", None)
        self.demos = None
        if self.adaptive:
            self.actor = [p for name, p in model.named_parameters()
                          if name != "log_std" and not name.startswith("critic.") and p.requires_grad]
            if adaptive_state is None:
                self.bc_steps, self.bc_horizon = 0, cfg.max_iterations
                self.demos = collect_demos(env, model.eval())
                model.train()
            else:
                self.adaptive.load_state_dict(adaptive_state["schedule"])
                self.bc_steps = adaptive_state["steps"]
                self.bc_horizon = adaptive_state["horizon"]
                self.demos = adaptive_state["demos"]
                if bc_cap(self.bc_steps, self.bc_horizon) and not self.demos:
                    raise ValueError("Missing active BC demonstrations")
        self.obs, _ = env.reset()
        self.asymmetric = "privileged" in self.obs
        self.value = None
        self.truth_steps = getattr(env.cfg, "truth_steps", 0)
        self.completed = 0
        self.alpha = truth_weight(0, self.truth_steps)
        if self.asymmetric:
            self.value = AsymmetricValue().to(env.device)
            self.opt.add_param_group(dict(params=self.value.parameters(), lr=1.e-4))
        self.memory = model.initial(env.num_envs)
        self.history = AMPHistory(self.obs["amp"], bank.history_offsets)

    def adaptive_state(self):
        return dict(steps=self.bc_steps, horizon=self.bc_horizon,
                    schedule=self.adaptive.state_dict(), demos=self.demos)

    def normalize(self, x):
        return ((x - self.mu) / self.sigma).clamp(-self.clip, self.clip)

    def update_style(self, pairs):
        if not len(pairs):
            return 0.
        t, tp1 = self.bank.sample_batch(len(pairs))
        expert = [self.normalize(x) for x in self.bank.build_transition(t, tp1)]
        real = self.disc(torch.cat(expert, 1))
        fake = self.disc(pairs)
        loss = .5 * ((real - 1).square().mean() + (fake + 1).square().mean())
        loss = loss + self.disc.compute_grad_pen(*expert)
        optimize(loss, self.disc_opt, self.disc.parameters())
        return loss.item()

    @torch.no_grad()
    def collect(self):
        e = self.env
        recorder = Recorder(e.cfg.depth_delay)
        actions, logp, rewards, values, pairs, valid, metrics = [], [], [], [], [], [], []
        privileged = []
        for _ in range(self.cfg.num_steps_per_env):
            policy = policy_input(self.obs, self.alpha)
            image = recorder.record(dict(self.obs, policy=policy), e.common_step_counter)
            mu, value, self.memory = self.model(policy, image, self.obs["stamp"], self.memory)
            if self.asymmetric:
                privileged.append(self.obs["privileged"].clone())
                value = self.value(value, privileged[-1])
            dist = self.model.distribution(mu)
            action = dist.sample()
            actions.append(action)
            logp.append(dist.log_prob(action).sum(-1))
            values.append(value)
            before = self.normalize(self.history.state())
            # Match ONNX before actuator delay. Keep the original Gaussian sample for PPO.
            command = applied_action(action, e.active_action_scale) if isinstance(self.model, EndToEndStudent) else action
            self.obs, task, term, timeout, info = e.step(command)
            done = term | timeout
            recorder.finish_step(done)
            self.memory = self.memory.reset(done)
            after, ok = self.history.advance(self.obs["amp"], done)
            after = self.normalize(after)
            pairs.append(torch.cat((before, after), 1))
            valid.append(ok)
            m = info["nav"]
            if self.adaptive:
                self.adaptive.observe(done, m["success"], m["recovered"], m["impact_level"])
            gate = ok.float() * torch.exp(-m["slip"] * 2.)
            reward, _, _ = self.disc.predict_amp_reward(before, after, task, style_weight=gate)
            rewards.append(reward.reshape(-1))
            stats = [m["success"].float(), done.float(), m["distance"], m["slip"],
                     m["contacts"].float(), m["waist_limit"].float()]
            if "impact" in m:
                stats.extend((m["impact"].float(), (m["impact"] & (m["push_count"] == 2)).float(),
                              (m["success"] & m["recovered"]).float()))
            metrics.append(torch.stack(stats, 1))
        _, bootstrap, _ = self.model(policy_input(self.obs, self.alpha), self.obs["depth"], self.obs["stamp"], self.memory)
        if self.asymmetric:
            bootstrap = self.value(bootstrap, self.obs["privileged"])
            self.privileged = torch.stack(privileged)
        seq = recorder.sequence()
        cfg = self.cfg.algorithm
        values = torch.stack(values)
        adv = gae(torch.stack(rewards), values, seq.done, bootstrap, cfg.gamma, cfg.lam)
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        return (seq, torch.stack(actions), torch.stack(logp), adv, returns,
                torch.cat(pairs)[torch.cat(valid)], torch.cat(metrics))

    def iteration(self):
        self.alpha = truth_weight(self.completed, self.truth_steps)
        if self.asymmetric and getattr(self.env, "perturb", None) is not None:
            self.env.perturb.measurement_gain = 1. - .5*self.alpha
        if self.truth_steps and self.completed == self.truth_steps:
            # Drop the entire teacher-conditioned history, including the first-frame token.
            self.obs, _ = self.env.reset()
            self.memory = self.model.initial(self.env.num_envs)
            self.history = AMPHistory(self.obs["amp"], self.bank.history_offsets)
        initial = self.memory.detach()
        seq, actions, old, adv, returns, pairs, metrics = self.collect()
        cfg = self.cfg.algorithm
        losses = []
        cap = bc_cap(self.bc_steps, self.bc_horizon) if self.adaptive else 0.
        anchors = []
        for _ in range(cfg.num_learning_epochs):
            order = torch.randperm(self.env.num_envs, device=actions.device)
            for ids in order.chunk(cfg.num_mini_batches):
                batch = seq.slice(0, len(seq.state), ids)
                mu, value, _ = batch.replay(self.model, initial.select(ids))
                if self.asymmetric:
                    value = self.value(value, self.privileged[:, ids])
                dist = self.model.distribution(mu)
                ratio = (dist.log_prob(actions[:, ids]).sum(-1) - old[:, ids]).exp()
                clipped = ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param)
                policy = -torch.minimum(ratio * adv[:, ids], clipped * adv[:, ids]).mean()
                critic = F.mse_loss(value, returns[:, ids])
                loss = policy + cfg.value_loss_coef * critic - cfg.entropy_coef * dist.entropy().sum(-1).mean()
                if cap:
                    imitation = demo_loss(self.model, self.demos, self.env.active_action_scale)
                    ratio_bc = anchored_step(loss, imitation, self.actor, self.opt, cfg.max_grad_norm, cap)
                    anchors.append(torch.stack((imitation.detach(), ratio_bc)))
                else:
                    optimize(loss, self.opt, (p for group in self.opt.param_groups for p in group["params"]),
                             cfg.max_grad_norm)
                losses.append(loss.detach())
        impacts = {}
        if metrics.shape[1] == 9:
            impacts = dict(impulses=int(metrics[:, 6].sum()), second_hits=int(metrics[:, 7].sum()),
                           recovered_finishes=int(metrics[:, 8].sum()))
        self.completed += 1
        if self.adaptive:
            self.bc_steps += 1
            mse, ratio = torch.stack(anchors).mean(0).tolist() if anchors else (0., 0.)
            impacts.update(bc_cap=cap, bc_mse=mse, bc_ratio=ratio, **self.adaptive.advance())
            if not bc_cap(self.bc_steps, self.bc_horizon):
                self.demos = None
        if self.asymmetric:
            impacts.update(truth_weight=self.alpha, estimator_iteration=self.completed,
                           measurement_gain=getattr(getattr(self.env, "perturb", None), "measurement_gain", 0.))
        return dict(loss=torch.stack(losses).mean().item(), discriminator=self.update_style(pairs), **impacts,
                    successes=int(metrics[:, 0].sum()), episodes=int(metrics[:, 1].sum()),
                    distance=metrics[:, 2].mean().item(), slip=metrics[:, 3].mean().item(),
                    contacts=metrics[:, 4].mean().item(), waist_limit=metrics[:, 5].mean().item())
