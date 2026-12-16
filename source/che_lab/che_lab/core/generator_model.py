"""10Hz Scene-Conditioned Two-Stage Diffusion Motion Generator (Kimodo x MotionBricks Inspired).

Architecture:
- Stage 1 (Root Trajectory Denoiser, Kimodo-style decomposition):
  Predicts future `H = 10` steps (@10Hz = 1.0s horizon) of local root motion `[dx_b, dy_b, target_pelvis_z, dyaw_b]`
  conditioned on 3D multi-layer obstacle rays (`105D`), goal polar vector (`3D`), and 4-frame motion history.
- Stage 2 (Body Articulation Denoiser):
  Predicts future `H = 10` steps of active whole-body joint poses `q_ref_rel` (`D = 29` or `23`) conditioned on
  the Stage-1 root trajectory embedding and scene context.
- Anti-Causal-Confusion & Real-Time Execution:
  Separates `scene_encoder(goal + rays)` from `hist_encoder(history)` with 35% history dropout during training
  (eliminating history-shortcut stagnation when approaching new obstacles) and uses `prediction_type="sample"` (`x0`)
  for bounded, rock-solid 4-step `DDIMScheduler` inference in `< 2 ms`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
import numpy as np
import torch
import torch.nn as nn

from .embodiment import EmbodimentSpec
from .perception import DEFAULT_RAY_CFG


@dataclass(frozen=True)
class MotionGeneratorCfg:
    horizon: int = 10                 # 1.0s future window at 10Hz
    history_frames: int = 4           # Past 4 frames at 10Hz
    d_model: int = 256
    nhead: int = 4
    num_layers: int = 3
    num_train_timesteps: int = 50
    num_infer_steps: int = 4          # Fast 4-step DDIM for <2ms real-time onboard planning
    history_dropout_prob: float = 0.35


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / max(half, 1)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TwoStageRootBodyDenoiser(nn.Module):
    """Two-stage Transformer `x0`-denoiser cleanly separating global root trajectory from local body articulation."""

    def __init__(self, dof_dim: int, ray_dim: int = DEFAULT_RAY_CFG.num_rays, cfg: MotionGeneratorCfg = MotionGeneratorCfg()) -> None:
        super().__init__()
        self.dof_dim = dof_dim
        self.ray_dim = ray_dim
        self.cfg = cfg
        self.root_dim = 4
        self.hist_flat_dim = cfg.history_frames * (1 + dof_dim)
        self.scene_flat_dim = 3 + ray_dim

        self.time_emb = nn.Sequential(
            SinusoidalTimestepEmbedding(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
        )
        self.hist_encoder = nn.Sequential(
            nn.Linear(self.hist_flat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.scene_encoder = nn.Sequential(
            nn.Linear(self.scene_flat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.horizon, cfg.d_model) * 0.02)

        # Stage 1: Root trajectory denoiser (`H x 4`)
        self.root_in_proj = nn.Linear(self.root_dim, cfg.d_model)
        root_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.nhead, dim_feedforward=cfg.d_model * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.root_transformer = nn.TransformerEncoder(root_layer, num_layers=max(1, cfg.num_layers - 1))
        self.root_head = nn.Linear(cfg.d_model, self.root_dim)

        # Stage 2: Full-body joint pose denoiser (`H x D`), conditioned on Stage-1 root hidden features
        self.body_in_proj = nn.Linear(self.dof_dim, cfg.d_model)
        body_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.nhead, dim_feedforward=cfg.d_model * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.body_transformer = nn.TransformerEncoder(body_layer, num_layers=cfg.num_layers)
        self.body_head = nn.Linear(cfg.d_model, self.dof_dim)

    def forward(self, noisy_traj: torch.Tensor, timesteps: torch.Tensor, cond_flat: torch.Tensor) -> torch.Tensor:
        """Predict clean `x0` trajectory `(B, H, 4 + D)` given noisy trajectory, timestep, and condition."""
        B = noisy_traj.shape[0]
        if timesteps.ndim == 0:
            timesteps = timesteps.expand(B)

        hist_part = cond_flat[:, : self.hist_flat_dim]
        scene_part = cond_flat[:, self.hist_flat_dim :]

        h_feat = self.hist_encoder(hist_part)
        s_feat = self.scene_encoder(scene_part)
        if self.training and self.cfg.history_dropout_prob > 0.0:
            keep = (torch.rand((B, 1), device=cond_flat.device) >= self.cfg.history_dropout_prob).to(h_feat.dtype)
            h_feat = h_feat * keep

        t_feat = self.time_emb(timesteps).unsqueeze(1)
        c_feat = torch.nn.functional.silu(s_feat + h_feat).unsqueeze(1)
        ctx = t_feat + c_feat + self.pos_emb

        noisy_root = noisy_traj[:, :, : self.root_dim]
        noisy_body = noisy_traj[:, :, self.root_dim :]

        h_root = self.root_transformer(self.root_in_proj(noisy_root) + ctx)
        pred_root = self.root_head(h_root)

        h_body = self.body_transformer(self.body_in_proj(noisy_body) + h_root + ctx)
        pred_body = self.body_head(h_body)
        return torch.cat([pred_root, pred_body], dim=-1)


class SceneConditionedMotionGenerator:
    """High-level wrapper handling `x0`-prediction training loss, 4-step DDIM sampling, and 50Hz Tracker streaming."""

    def __init__(
        self,
        spec: EmbodimentSpec,
        cfg: MotionGeneratorCfg = MotionGeneratorCfg(),
        device: str | torch.device = "cpu",
    ) -> None:
        self.spec = spec
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = TwoStageRootBodyDenoiser(dof_dim=spec.num_actions, cfg=cfg).to(self.device)

        self.train_scheduler = DDPMScheduler(
            num_train_timesteps=cfg.num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=False,
            prediction_type="sample",
        )
        self.infer_scheduler = DDIMScheduler(
            num_train_timesteps=cfg.num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=False,
            prediction_type="sample",
        )
        self.infer_scheduler.set_timesteps(cfg.num_infer_steps, device=self.device)

        self._hist_buffer = np.zeros((cfg.history_frames, 1 + spec.num_actions), dtype=np.float32)
        self._hist_buffer[:, 0] = spec.nominal_pelvis_z
        self._active_plan: np.ndarray | None = None
        self._substep_counter: int = 0

    def reset_stream(self) -> None:
        self._hist_buffer[:] = 0.0
        self._hist_buffer[:, 0] = self.spec.nominal_pelvis_z
        self._active_plan = None
        self._substep_counter = 0

    def compute_training_loss(self, clean_traj: torch.Tensor, cond_flat: torch.Tensor) -> torch.Tensor:
        """Direct `x0` sample-prediction MSE loss with 3x root trajectory weighting."""
        B = clean_traj.shape[0]
        noise = torch.randn_like(clean_traj)
        timesteps = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=self.device, dtype=torch.long)
        noisy = self.train_scheduler.add_noise(clean_traj, noise, timesteps)
        pred_x0 = self.model(noisy, timesteps, cond_flat)

        root_loss = torch.mean((pred_x0[:, :, :4] - clean_traj[:, :, :4]) ** 2)
        body_loss = torch.mean((pred_x0[:, :, 4:] - clean_traj[:, :, 4:]) ** 2)
        return 3.0 * root_loss + body_loss

    @torch.no_grad()
    def generate_plan_10hz(self, cond_flat: torch.Tensor) -> torch.Tensor:
        """Synthesize `(B, H, 4 + D)` future trajectory in 4 deterministic DDIM steps."""
        self.model.eval()
        B = cond_flat.shape[0]
        # Deterministic zero-seed initial latent in eval for repeatable low-jitter robot motion
        gen_rng = torch.Generator(device=self.device).manual_seed(0)
        sample = torch.randn(
            (B, self.cfg.horizon, 4 + self.spec.num_actions),
            generator=gen_rng,
            device=self.device,
            dtype=torch.float32,
        )
        self.infer_scheduler.set_timesteps(self.cfg.num_infer_steps, device=self.device)
        for t in self.infer_scheduler.timesteps:
            pred_x0 = self.model(sample, t, cond_flat)
            sample = self.infer_scheduler.step(pred_x0, t, sample, eta=0.0).prev_sample
        return sample

    def step_50hz_tracker_reference(
        self,
        pelvis_z: float,
        joint_pos_active: np.ndarray,
        goal_polar_3d: np.ndarray,
        rays_3d_norm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run Generator every 5 tracker ticks (10Hz) and linearly interpolate 50Hz `(ref_root_delta_4d, ref_q_active)`."""
        q_rel = (joint_pos_active - self.spec.default_active_pos).astype(np.float32)
        if self._active_plan is None or self._substep_counter >= 5:
            self._hist_buffer[:-1] = self._hist_buffer[1:]
            self._hist_buffer[-1, 0] = float(pelvis_z)
            self._hist_buffer[-1, 1:] = q_rel

            cond_np = np.concatenate(
                [self._hist_buffer.reshape(-1), goal_polar_3d.astype(np.float32), rays_3d_norm.astype(np.float32)],
                axis=0,
            )
            cond_t = torch.tensor(cond_np, dtype=torch.float32, device=self.device).unsqueeze(0)
            self._active_plan = self.generate_plan_10hz(cond_t)[0].cpu().numpy()
            self._substep_counter = 0

        alpha = float(self._substep_counter + 1) / 5.0
        self._substep_counter += 1

        step0 = self._active_plan[0]
        step1 = self._active_plan[1] if self._active_plan.shape[0] > 1 else step0
        interp = (1.0 - alpha) * step0 + alpha * step1

        ref_root_4d = np.array(
            [interp[0] * 0.2, interp[1] * 0.2, interp[2], interp[3] * 0.2],
            dtype=np.float32,
        )
        ref_q_active = (self.spec.default_active_pos + interp[4:]).astype(np.float32)
        return ref_root_4d, ref_q_active

    def save(self, path: str) -> None:
        torch.save(
            {
                "robot_name": self.spec.robot_name,
                "dof_mode": self.spec.dof_mode,
                "cfg": self.cfg.__dict__,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
