"""First X2 navigation course. Keep teacher commands outside the student's input."""
import torch
from isaaclab import sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg, TiledCamera, TiledCameraCfg
from isaaclab.utils import configclass

from che_lab.core.obs_builder import build_obs_torch
from che_lab.core.x2_estimator import SensorState
from che_lab.core.x2_nav import local_xy
from che_lab.core.x2_corridor import CorridorMeter, MixedMeter, MIXED_WIDTH
from che_lab.core.x2_transfer import (
    AdaptiveImpacts, ImpactSchedule, PushSchedule, TransferNoise, balanced, lateral_risk, sample_dynamics,
)
from che_lab.core.x2_table import TableMeter, table_panels
from che_lab.core.x2_beam import BEAM_SIZE, HEAD_RADIUS, beam_commands, beam_progress
from che_lab.core.x2_door import DOOR_WIDTH, DOOR_THICKNESS, WALL_SPAN, WALL_HEIGHT, door_progress
from che_lab.core.perception import quat_wxyz_to_yaw_torch
from che_lab.core.x2_nav import (
    CAMERA, DT, GOAL_RADIUS, STATE_DIM, VISION_PERIOD, Approach, DepthStream, StopMeter, student_state,
    POST_SIZE, course_layout, pillar_contact, with_course_heading,
)
from .direct_nav_env import CHENavigationDirectEnv, CHENavigationEnvCfg


@configclass
class X2NavCfg(CHENavigationEnvCfg):
    robot_name: str = "x2"
    dof_mode: int = 29
    # Reuse v2 actuation, contact and AMP layout. The public policy layout is overridden below.
    obs_mode: str = "posture_5d"
    x2_posture_control: bool = True
    x2_alignment: bool = True
    x2_reference_start_probability: float = 0.
    rerender_on_reset: bool = True
    depth_delay: int = 1
    depth_dropout: float = .03
    depth_holes: float = .015
    brake_at: float = .62
    course: str = "straight"
    blind: bool = False
    end_to_end: bool = False
    estimated_state: bool = False
    truth_steps: int = 0
    distill: bool = False
    offset_beam: bool = False
    resample_mixed: bool = False
    sim2real: str = "off"
    dynamics: str = "off"
    push_profile: str = "default"
    head_pitch: float = 0.
    door_thickness: float = DOOR_THICKNESS
    head_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/head_pitch_link/DepthCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=CAMERA.position, rot=CAMERA.rotation, convention="world"),
        width=CAMERA.width, height=CAMERA.height, data_types=["distance_to_image_plane"],
        update_period=0.,
        spawn=sim_utils.PinholeCameraCfg(focal_length=CAMERA.fx, horizontal_aperture=float(CAMERA.width),
                                         clipping_range=(.01, CAMERA.far)),
    )

    def __post_init__(self):
        super().__post_init__()
        self.observation_space = STATE_DIM + 2
        self.state_space = 0
        self.scene.num_envs = 64
        self.scene.env_spacing = 16.
        self.sim.render_interval = self.decimation * VISION_PERIOD


class X2NavEnv(CHENavigationDirectEnv):
    def _setup_task_sensors(self):
        self.camera = TiledCamera(self.cfg.head_camera)
        self.scene.sensors["head_depth"] = self.camera
        mixed = self.cfg.course == "mixed"
        beam = self.cfg.course in ("beam", "corridor", "mixed")
        door = self.cfg.course in ("door", "corridor", "mixed")
        table = self.cfg.course == "table"
        if beam or door or table:
            # The simplified URDF has a visual head, but no collision shape.
            guard = sim_utils.SphereCfg(radius=HEAD_RADIUS, visible=False,
                                        collision_props=sim_utils.CollisionPropertiesCfg())
            guard.func("/World/envs/env_0/Robot/head_pitch_link/nav_guard", guard)
        self.barriers = []
        panels = []
        if table:
            self.layout = torch.as_tensor(course_layout("table", self.num_envs, self.cfg.seed), device=self.device)
            self.table_positions = {}
            for name, size, coords in table_panels(self.layout):
                panels.append((name, size, tuple(coords[0].tolist())))
                self.table_positions[name] = coords
        if door:
            size = (self.cfg.door_thickness, WALL_SPAN, WALL_HEIGHT)
            width = MIXED_WIDTH if mixed else DOOR_WIDTH
            panels = [(name, size, (2.6, sign * (WALL_SPAN + width) / 2, WALL_HEIGHT / 2))
                      for name, sign in (("LeftJamb", 1), ("RightJamb", -1))]
        if beam:
            panels.append(("Beam", BEAM_SIZE, (1.72, 0., 1.30)))
        if self.cfg.course in ("pillar", "corridor", "mixed"):
            panels.append(("Pillar", POST_SIZE, (1.75, .1, .81)))
        if mixed:
            panels.append(("Repeat", POST_SIZE, (-5., 0., .81)))
        for name, size, xyz in panels:
            path = "/World/envs/env_.*/" + name
            body = RigidObject(RigidObjectCfg(
                prim_path=path,
                spawn=sim_utils.CuboidCfg(
                    size=size, activate_contact_sensors=True,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.88, .32, .12))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=xyz)))
            sensor = ContactSensor(ContactSensorCfg(prim_path=path, history_length=self.cfg.decimation))
            self.scene.rigid_objects[name] = body
            self.scene.sensors[name + "_contact"] = sensor
            self.barriers.append((body, sensor, name))

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        if abs(self.step_dt - DT) > 1e-6:
            raise ValueError("X2 navigation requires 50 Hz control")
        self.stream = DepthStream(self.num_envs, self.device, cfg.depth_delay, cfg.depth_dropout, cfg.depth_holes)
        self.perturb = (TransferNoise(cfg.sim2real, self.num_envs, self.device, cfg.seed)
                        if cfg.sim2real != "off" else None)
        self.stop = StopMeter(self.num_envs, self.device)
        self.approach = None if cfg.end_to_end else Approach(self.num_envs, self.device, cfg.brake_at)
        self.estimator = SensorState(self.num_envs, self.device) if cfg.estimated_state else None
        self.last_command = torch.zeros_like(self.actions)
        self.previous_pose = torch.zeros(self.num_envs, 3, device=self.device)
        self.last_yaw = torch.zeros(self.num_envs, device=self.device)
        self.start_yaw = torch.zeros_like(self.last_yaw)
        self.adaptive = (AdaptiveImpacts(self.num_envs, self.device, cfg.seed)
                         if cfg.push_profile == "adaptive" else None)
        if self.adaptive:
            self.layout = torch.as_tensor(self.adaptive.layout(), device=self.device)
        elif cfg.course != "table":
            layout = course_layout(cfg.course, self.num_envs, cfg.seed, distill=cfg.distill,
                                   offset_beam=cfg.offset_beam)
            self.layout = torch.as_tensor(layout, device=self.device)
        self.post_xy = self.scene.env_origins[:, :2] + self.layout[:, 3:5]
        self.under_beam = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if cfg.course == "door":
            self.in_door = torch.zeros_like(self.under_beam)
        if cfg.course in ("corridor", "mixed"):
            meter = MixedMeter if cfg.course == "mixed" else CorridorMeter
            self.transit = meter(self.layout, cfg.door_thickness)
            if cfg.resample_mixed:
                self.transit.prepare_routes(cfg.seed)
            self.head_id = self.robot.body_names.index("head_pitch_link")
        if cfg.course == "table":
            self.transit = TableMeter(self.layout)
            self.head_id = self.robot.body_names.index("head_pitch_link")
        if cfg.course == "beam":
            # Match goal and head guard across lanes. Only physics and scoring see this flag.
            self.open_lane = (torch.arange(self.num_envs, device=self.device) % 2 == 1) & cfg.distill
            if self.adaptive:
                self.open_lane = self.adaptive.group == 4
            self.post_xy[:, 1] = self.scene.env_origins[:, 1]
            self.head_id = self.robot.body_names.index("head_pitch_link")
            self.shoulders = [self.robot.body_names.index(s + "_shoulder_roll_link") for s in ("left", "right")]
            self.chest_id = self.robot.body_names.index("torso_link")
        self.push = None
        if cfg.dynamics != "off":
            self._init_dynamics()
        if self.adaptive:
            self.push = self.adaptive
            mass = self.robot.root_physx_view.get_masses().to(self.device)
            self.mass_fraction = mass / mass.sum(1, keepdim=True)
        elif cfg.push_profile != "default":
            self.push = ImpactSchedule(cfg.push_profile, self.num_envs, self.device, cfg.seed)
        elif cfg.dynamics != "off":
            delays = torch.tensor([p.delay_ticks for p in self.dynamics], device=self.device)
            self.push = PushSchedule(cfg.course, delays)
            self.push_velocity = torch.tensor([(p.push_x, p.push_y) for p in self.dynamics],
                                              dtype=torch.float32, device=self.device)
        self._observed_tick = -1

    def _init_dynamics(self):
        # PhysX material and mass updates are CPU operations. Apply once to the
        # original asset, never multiply previously randomized values at reset.
        self.dynamics = [sample_dynamics(self.cfg.dynamics, self.cfg.seed+i) for i in range(self.num_envs)]
        view = self.robot.root_physx_view
        ids = torch.arange(self.num_envs, dtype=torch.int, device="cpu")
        materials = view.get_material_properties()
        materials[:, :, :2] *= torch.tensor([p.friction for p in self.dynamics])[:, None, None]
        view.set_material_properties(materials, ids)
        scale = torch.tensor([p.mass for p in self.dynamics], dtype=torch.float32)[:, None]
        view.set_masses(view.get_masses() * scale, ids)
        view.set_inertias(view.get_inertias() * scale[:, :, None], ids)
        joints = self.active_joint_ids
        kp = torch.tensor([p.stiffness for p in self.dynamics], device=self.device)[:, None]
        kd = torch.tensor([p.damping for p in self.dynamics], device=self.device)[:, None]
        self.robot.write_joint_stiffness_to_sim(self.robot.data.joint_stiffness[:, joints] * kp, joint_ids=joints)
        self.robot.write_joint_damping_to_sim(self.robot.data.joint_damping[:, joints] * kd, joint_ids=joints)

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        self.squat_schedule.cancel(env_ids)
        self.stream.reset(env_ids)
        self.last_command[env_ids] = 0.
        if self.estimator:
            self.estimator.reset(env_ids)
        if self.perturb:
            self.perturb.reset(env_ids)
        if self.push:
            self.push.reset(env_ids)
        self.stop.reset(env_ids)
        if self.approach is not None:
            self.approach.reset(env_ids)
            self.commands_5d[env_ids] = self.approach.commands()[env_ids]
        else:
            self.commands_5d[env_ids] = 0.
        corridor = self.cfg.course in ("corridor", "mixed")
        if corridor or self.cfg.course == "table":
            self.transit.reset(env_ids)
            if self.cfg.resample_mixed:
                self.post_xy[env_ids] = self.scene.env_origins[env_ids, :2] + self.layout[env_ids, 3:5]
        self.previous_pose[env_ids, :2] = self.scene.env_origins[env_ids, :2]
        initial = self.layout[env_ids, 2]
        if self.cfg.course in ("turn", "door", "mixed") or self.cfg.offset_beam:
            root = self.robot.data.default_root_state[env_ids, :7].clone()
            root[:, :3] += self.scene.env_origins[env_ids]
            root[:, 3], root[:, 6] = (.5 * initial).cos(), (.5 * initial).sin()
            self.robot.write_root_pose_to_sim(root, env_ids)
            self.command_state.reset(env_ids, initial, .635)
        if self.cfg.course == "door":
            self.in_door[env_ids] = False
        for body, _, name in self.barriers:
            pose = body.data.default_root_state[env_ids, :7].clone()
            pose[:, :2] += self.scene.env_origins[env_ids, :2]
            if self.cfg.course == "table":
                pose[:, :3] = self.scene.env_origins[env_ids] + self.table_positions[name][env_ids]
            elif name == "Pillar":
                pose[:, :2] = self.post_xy[env_ids]
            elif name == "Repeat":
                offset = self.layout[env_ids, 9:11]
                pose[:, :2] = torch.where(offset[:, :1] > 0, self.scene.env_origins[env_ids,:2]+offset, pose[:, :2])
            elif name == "Beam":
                self.under_beam[env_ids] = False
                idx = 5 if corridor else 3
                pose[:, 0] = self.scene.env_origins[env_ids, 0] + self.layout[env_ids, idx]
                pose[:, 2] = self.layout[env_ids, idx+1] + BEAM_SIZE[2] / 2.
                if self.cfg.course == "beam":
                    pose[:, 2] += self.open_lane[env_ids] * (CAMERA.far + 2.)
            else:
                pose[:, 0] = self.scene.env_origins[env_ids, 0] + self.layout[env_ids, 7 if corridor else 3]
                if self.cfg.course == "mixed":
                    pose[:, 1] += self.layout[env_ids, 8]
            body.write_root_pose_to_sim(pose, env_ids)
        self.start_yaw[env_ids] = initial
        self.previous_pose[env_ids, 2] = initial
        self.last_yaw[env_ids] = initial
        self.goal_xy_w[env_ids] = self.scene.env_origins[env_ids, :2]
        self.goal_xy_w[env_ids] += self.layout[env_ids, :2]
        self.prev_goal_dist[env_ids] = self.layout[env_ids, :2].norm(dim=1)
        self._observed_tick = -1

    def _pre_physics_step(self, actions):
        self.last_command.copy_(actions)
        super()._pre_physics_step(self.perturb.actuate(actions) if self.perturb else actions)
        if self.push:
            root = self.robot.data.root_pos_w
            if self.adaptive:
                # A shallower crouch cannot bypass a scheduled disturbance.
                at_beam = root[:, 0] >= self.post_xy[:, 0] - BEAM_SIZE[0] / 2
                trigger = self.push.step(root[:, 2], at_beam)
            else:
                trigger = self.push.step(root[:, 2])
            ids = trigger.nonzero(as_tuple=True)[0]
            if len(ids):
                velocity = self.robot.data.root_vel_w[ids].clone()
                delta = self.push.velocity if isinstance(self.push, ImpactSchedule) else self.push_velocity
                velocity[:, :2] += delta[ids]
                self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)

    def teacher_observation(self):
        if self.approach is None:
            raise RuntimeError("Posture commands are disabled for end-to-end navigation")
        d = self.robot.data
        return build_obs_torch(
            self.robot_spec, "posture_5d", d.root_ang_vel_b, d.projected_gravity_b,
            d.joint_pos[:, self.active_joint_ids], d.joint_vel[:, self.active_joint_ids],
            self.actions, pelvis_z=d.root_pos_w[:, 2], cmd=self._effective_commands(),
            height_error=True, heading_error=self.command_state.error,
        ).clamp(-500, 500)

    def _get_observations(self):
        tick = self.common_step_counter
        if tick == self._observed_tick:
            return self._nav_obs
        d = self.robot.data
        capture = None
        if tick % VISION_PERIOD == 0:
            capture = self.camera.data.output["distance_to_image_plane"].squeeze(-1)
            if self.perturb:
                capture = self.perturb.depth(capture)
            if self.cfg.blind:
                capture = torch.zeros_like(capture)
        old_stamp = self.stream.stamp.clone()
        age = self.stream.update(tick, capture)
        pose = torch.cat((d.root_pos_w[:, :2], quat_wxyz_to_yaw_torch(d.root_quat_w)[:, None]), 1)
        if self.perturb and not self.estimator:
            pose = self.perturb.pose(pose, self.scene.env_origins[:, :2])
        ids = self.active_joint_ids
        state = student_state(d.root_ang_vel_b, d.projected_gravity_b, d.root_pos_w[:, 2],
                              d.joint_pos[:, ids] - self.default_all_jpos[:, ids],
                              d.joint_vel[:, ids], self.actions, self.goal_xy_w, pose, self.previous_pose, age)
        self.previous_pose = torch.where((self.stream.stamp > old_stamp)[:, None], pose, self.previous_pose)
        # Never label a student's squat or side-step from the teacher planner.
        cmd = torch.zeros_like(self.commands_5d)
        vx, vy = d.root_lin_vel_b[:, :2].unbind(1)
        side = (vy.abs() > .12) & (vy.abs() > vx.abs())
        cmd[:, 4] = torch.where(d.root_pos_w[:, 2] <= .52, 1., 2. * side.float())
        state = with_course_heading(state, pose[:, 2] - self.start_yaw)
        extra = {}
        if self.estimator:
            # Separate streams. The actor sees only measurements and the user goal
            # in the starting frame. Absolute pose remains training-only.
            extra["oracle"] = state
            extra["privileged"] = torch.cat((
                d.root_lin_vel_b, d.root_ang_vel_b, d.root_pos_w[:, 2:3],
                state[:, 94:97]), 1)
            goal_start = local_xy(self.layout[:, :2], self.layout[:, 2])
            state = self.estimator.observe(
                d.root_ang_vel_b, d.projected_gravity_b, d.joint_pos[:, ids], d.joint_vel[:, ids],
                self.last_command, goal_start, age, self.stream.stamp > old_stamp, self.perturb)
        elif self.perturb:
            self.perturb.state(state)
        self._nav_obs = dict(policy=state, amp=self._get_amp_obs(cmd),
                             depth=self.stream.image, stamp=self.stream.stamp.clone(), **extra)
        self._observed_tick = tick
        return self._nav_obs

    def _get_dones(self):
        d = self.robot.data
        fallen, _ = super()._get_dones()
        distance = (self.goal_xy_w - d.root_pos_w[:, :2]).norm(dim=1)
        yaw = quat_wxyz_to_yaw_torch(d.root_quat_w)
        delta = yaw - self.last_yaw
        self.last_yaw.copy_(yaw)
        rate = torch.atan2(delta.sin(), delta.cos()) / self.step_dt
        upright = (d.projected_gravity_b[:, 2] < -.95) & (d.root_pos_w[:, 2] >= .58)
        timeout = self.episode_length_buf >= self.max_episode_length
        self.collision = torch.zeros_like(fallen)
        self.clearance = torch.full_like(distance, float("inf"))
        for _, sensor, _ in self.barriers:
            self.collision |= pillar_contact(sensor.data.net_forces_w_history)
        if self.cfg.course == "door":
            delta_xy = d.root_pos_w[:, :2] - self.post_xy
            rear = d.body_pos_w[:, :, 0].amin(1) - self.post_xy[:, 0]
            self.in_door, self.cleared, ready = door_progress(
                self.in_door, delta_xy[:, 0], delta_xy[:, 1], rear, yaw, self.cfg.door_thickness)
            self.early = self.in_door & ~self.cleared & (yaw.sin().abs() <= .94)
            self.rear_margin = rear - self.cfg.door_thickness / 2
            upright &= ready
        if self.cfg.course == "beam":
            relative = d.body_pos_w - self.scene.env_origins[:, None, :]
            head = relative[:, self.head_id]
            self.under_beam, self.cleared, self.clearance = beam_progress(
                self.under_beam, head, self.layout[:, 3], self.layout[:, 4],
                relative[:, :, 0].amin(1), d.root_pos_w[:, 2])
            self.under_beam &= ~self.open_lane
            self.cleared &= ~self.open_lane
            self.clearance.masked_fill_(self.open_lane, float("inf"))
            upright &= self.cleared | self.open_lane
        elif self.cfg.course == "pillar":
            # Diagnostic only: horizontal offsets of link origins from the box.
            delta = (d.body_pos_w[:, :, :2] - self.post_xy[:, None]).abs() - POST_SIZE[0] / 2.
            self.clearance = delta.clamp_min(0.).norm(dim=-1).amin(dim=1)
        if self.cfg.course == "table":
            relative = d.body_pos_w - self.scene.env_origins[:, None, :]
            upright &= self.transit.step(d.root_pos_w - self.scene.env_origins, relative[:, self.head_id],
                                         relative[:, :, 0].amin(1))
            self.early = self.transit.early
            self.clearance = self.transit.gap
        if self.cfg.course in ("corridor", "mixed"):
            relative = d.body_pos_w - self.scene.env_origins[:, None, :]
            upright &= self.transit.step(d.root_pos_w - self.scene.env_origins, relative[:, self.head_id],
                                         relative[:, :, 0].amin(1), yaw)
            self.early = self.transit.early
            self.clearance = self.transit.gap
        failed = fallen | self.collision
        if self.cfg.course in ("door", "corridor", "mixed", "table"):
            failed |= self.early
        self.stopped, self.success = self.stop.update(distance, d.root_lin_vel_w[:, :2], rate, upright,
                                                       failed | timeout)
        self.fallen, self.distance = fallen, distance
        return failed | self.success, timeout

    def _get_rewards(self):
        d = self.robot.data
        progress = (self.prev_goal_dist - self.distance) / self.step_dt
        if self.approach is not None:
            self.command_state.advance(self._effective_commands(), self.last_yaw)
            self.approach.advance(self.distance)
            self.commands_5d.copy_(self.approach.commands())
            if self.cfg.course == "beam":
                relative = d.root_pos_w - self.scene.env_origins
                self.commands_5d.copy_(beam_commands(self.commands_5d, self.layout[:, 3] - relative[:, 0],
                                                     relative[:, 1]))
        support = self.contact_sensor.data.net_forces_w[:, self.foot_sensor_ids, 2] > 10.
        foot_speed = d.body_lin_vel_w[:, self.foot_body_ids, :2].norm(dim=-1)
        slip = (foot_speed * support).sum(1) / support.sum(1).clamp_min(1)
        speed = d.root_lin_vel_w[:, :2].norm(dim=1)
        smooth = (self.actions - self.prev_actions).square().mean(1)
        waist_limit = (self.actions[:, 12:15] * self.active_action_scale[:, 12:15]).abs()
        at_limit = ((waist_limit[:, 0] >= .349) | (waist_limit[:, 1] >= .239) | (waist_limit[:, 2] >= .313))
        reward = (2. * progress + self.stopped.float() - .3 * slip - .02 * smooth
                  - .4 * (self.distance <= GOAL_RADIUS) * speed - .05 * at_limit
                  - 5. * self.fallen - 8. * self.collision + 10. * self.success)
        self.extras["nav"] = dict(success=self.success, fallen=self.fallen, distance=self.distance,
                                  held=self.stop.held.clone(), speed=speed, slip=slip,
                                  contacts=support.sum(1), waist_limit=at_limit,
                                  collision=self.collision, clearance=self.clearance)
        if self.cfg.course == "door":
            reward += .2 * self.cleared.float() - 5. * self.early.float()
            self.extras["nav"].update(entered=self.in_door.clone(), cleared=self.cleared, early=self.early,
                                      yaw=self.last_yaw.clone(), rear=self.rear_margin,
                                      lateral=d.root_pos_w[:, 1] - self.post_xy[:, 1])
        if self.cfg.course == "beam":
            height = d.root_pos_w[:, 2]
            reward += .2 * (self.cleared & (height >= .58)).float() - .4 * (.045 - self.clearance).clamp_min(0.)
            self.extras["nav"].update(
                pelvis=height.clone(), head_top=d.body_pos_w[:, self.head_id, 2] + HEAD_RADIUS,
                shoulder=d.body_pos_w[:, self.shoulders, 2].amax(dim=1),
                torso=d.body_pos_w[:, self.chest_id, 2].clone(),
                entered=self.under_beam.clone(), cleared=self.cleared.clone())
        if self.push:
            # Penalize excessive tilt and angular speed without suppressing normal crouch lean.
            tilt = d.projected_gravity_b[:, :2].abs()
            excess = (tilt[:, 0] - .32).relu() + (tilt[:, 1] - .15).relu()
            rate = d.root_ang_vel_b[:, :2].norm(dim=1)
            posture_cost = 2. * excess + .05 * (rate - 1.5).relu()
            if self.adaptive:
                # Allow a brief lean and a corrective step. No relaxation of
                # collision, joint, contact, fall or completion constraints.
                hit = self.push.fired
                early = hit & (self.push.since < round(.30 / self.step_dt))
                posture_cost *= torch.where(early, .35, 1.)
                active = hit & (self.push.since < self.push.recovery_ticks)
                com = (self.mass_fraction[:, :, None] * d.body_com_pos_w).sum(1)
                vy = (self.mass_fraction * d.body_com_lin_vel_w[:, :, 1]).sum(1)
                miss = lateral_risk(com[:, 1], vy, com[:, 2] - self.scene.env_origins[:, 2],
                                    d.body_pos_w[:, self.foot_body_ids, 1], support)
                load = d.applied_torque[:, self.active_joint_ids].abs()
                rated = d.joint_effort_limits[:, self.active_joint_ids].clamp_min(1.)
                reward -= .1 * (load / rated - .85).relu().clamp_max(1.).amax(1)
                reward -= active * (.50 * miss + .10 * (vy.abs() - .12).relu().clamp_max(1.))
                reward += 5. * self.success.float()
                self.extras["nav"]["impact_level"] = self.push.active.clone()
            reward -= posture_cost
            stable = balanced(tilt[:, 0], tilt[:, 1], rate) & ~self.fallen & ~self.collision
            self.extras["nav"].update(pushed=self.push.fired.clone(), balanced=stable)
            if isinstance(self.push, ImpactSchedule):
                # Reward and diagnostics only. The student never observes the impulse.
                reward += self.push.reward(stable, self.distance, self.prev_goal_dist)
                self.extras["nav"].update(push_count=self.push.count.clone(),
                                          impact=self.push.fired & (self.push.since == 0),
                                          recovered=self.push.credited.clone())
        self.prev_goal_dist.copy_(self.distance)
        if self.cfg.course in ("corridor", "mixed", "table"):
            reward -= 5. * self.early.float() + .4 * (.045 - self.clearance).clamp_min(0.)
            self.extras["nav"].update(stage=self.transit.stage.clone(), early=self.early.clone(),
                                      xyz=d.root_pos_w - self.scene.env_origins, yaw=self.last_yaw.clone())
        return reward
