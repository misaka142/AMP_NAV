"""Contiguous truncated BPTT for X2 demonstrations and on-policy PPO + temporal AMP."""
import torch
from torch.nn import functional as F

from che_lab.core.x2_nav import applied_action
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator, AMPHistory
from rsl_rl_amp.storage.nav_sequence import Recorder


def optimize(loss, optimizer, parameters, limit=1.):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
    optimizer.step()


def imitate(model, optimizer, sequence, labels, lengths, scale, steps=50):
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
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return total.item()


def gae(rewards, values, dones, bootstrap, gamma, lam):
    # Finite-horizon course. Both timeouts and falls are failures, with no bootstrap.
    tail = torch.zeros_like(bootstrap)
    result = torch.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        tail = rewards[t] - values[t] + gamma * (~dones[t]) * (bootstrap + lam * tail)
        result[t] = tail
        bootstrap = values[t]
    return result


class NavPPO:
    """Unroll once online, then replay from the same detached memory for every PPO epoch."""

    def __init__(self, env, model, bank, teacher, cfg):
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
        self.obs, _ = env.reset()
        self.memory = model.initial(env.num_envs)
        self.history = AMPHistory(self.obs["amp"], bank.history_offsets)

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
        for _ in range(self.cfg.num_steps_per_env):
            image = recorder.record(self.obs, e.common_step_counter)
            mu, value, self.memory = self.model(self.obs["policy"], image, self.obs["stamp"], self.memory)
            dist = self.model.distribution(mu)
            action = dist.sample()
            actions.append(action)
            logp.append(dist.log_prob(action).sum(-1))
            values.append(value)
            before = self.normalize(self.history.state())
            self.obs, task, term, timeout, info = e.step(action)
            done = term | timeout
            recorder.finish_step(done)
            self.memory = self.memory.reset(done)
            after, ok = self.history.advance(self.obs["amp"], done)
            after = self.normalize(after)
            pairs.append(torch.cat((before, after), 1))
            valid.append(ok)
            m = info["nav"]
            gate = ok.float() * torch.exp(-m["slip"] * 2.)
            reward, _, _ = self.disc.predict_amp_reward(before, after, task, style_weight=gate)
            rewards.append(reward.reshape(-1))
            metrics.append(torch.stack((m["success"].float(), done.float(), m["distance"], m["slip"],
                                        m["contacts"].float(), m["waist_limit"].float()), 1))
        _, bootstrap, _ = self.model(self.obs["policy"], self.obs["depth"], self.obs["stamp"], self.memory)
        seq = recorder.sequence()
        cfg = self.cfg.algorithm
        values = torch.stack(values)
        adv = gae(torch.stack(rewards), values, seq.done, bootstrap, cfg.gamma, cfg.lam)
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        return (seq, torch.stack(actions), torch.stack(logp), adv, returns,
                torch.cat(pairs)[torch.cat(valid)], torch.cat(metrics))

    def iteration(self):
        initial = self.memory.detach()
        seq, actions, old, adv, returns, pairs, metrics = self.collect()
        cfg = self.cfg.algorithm
        losses = []
        for _ in range(cfg.num_learning_epochs):
            order = torch.randperm(self.env.num_envs, device=actions.device)
            for ids in order.chunk(cfg.num_mini_batches):
                batch = seq.slice(0, len(seq.state), ids)
                mu, value, _ = batch.replay(self.model, initial.select(ids))
                dist = self.model.distribution(mu)
                ratio = (dist.log_prob(actions[:, ids]).sum(-1) - old[:, ids]).exp()
                clipped = ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param)
                policy = -torch.minimum(ratio * adv[:, ids], clipped * adv[:, ids]).mean()
                critic = F.mse_loss(value, returns[:, ids])
                loss = policy + cfg.value_loss_coef * critic - cfg.entropy_coef * dist.entropy().sum(-1).mean()
                optimize(loss, self.opt, self.model.parameters(), cfg.max_grad_norm)
                losses.append(loss.detach())
        return dict(loss=torch.stack(losses).mean().item(), discriminator=self.update_style(pairs),
                    successes=int(metrics[:, 0].sum()), episodes=int(metrics[:, 1].sum()),
                    distance=metrics[:, 2].mean().item(), slip=metrics[:, 3].mean().item(),
                    contacts=metrics[:, 4].mean().item(), waist_limit=metrics[:, 5].mean().item())
