"""Sensor-only X2 observation and privileged critic contracts."""
import torch

from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core import x2_nav
from rsl_rl_amp.algorithms import nav_learning


def test_sensor_state_reset_and_height():
    from che_lab.core.x2_estimator import SensorState
    state = SensorState(2, "cpu")
    q = torch.zeros(2, 29)
    gyro = torch.zeros(2, 3)
    gravity = torch.tensor([[0., 0., -1.]]).repeat(2, 1)
    target = torch.tensor([[3., 0.], [0., 3.]])
    def step():
        return state.observe(gyro, gravity, q, torch.zeros_like(q), torch.zeros_like(q), target,
                             torch.zeros(2), torch.ones(2, dtype=torch.bool))
    a = step()
    assert a.shape == (2, 103)
    torch.testing.assert_close(a[:, 6], torch.full((2,), .13685 + .1831 + .282 + .073))
    torch.testing.assert_close(a[:, 95:97], torch.eye(2))
    gyro[:, 2] = 1.
    for _ in range(5):
        step()
    state.reset(torch.tensor([1]))
    b = step()
    assert b[0, 101] > .08
    torch.testing.assert_close(a[1], b[1].index_copy(0, torch.arange(3), a[1, :3]))
    q[:, 0:12] = torch.tensor([-.8, 0., 0., 1.6, -.8, 0.] * 2)
    assert (step()[:, 6] < a[:, 6] - .12).all()


def test_sensors_with_no_perturbation_reproduce_static_stance():
    from che_lab.core.x2_estimator import SensorState
    model = SensorState(2, "cpu")
    q = torch.tensor(get_embodiment_spec("x2", 29).default_active_pos, dtype=torch.float32).repeat(2, 1)
    inputs = (torch.zeros(2, 3), torch.tensor([[0., 0., -1.]]).repeat(2, 1), q,
              q*0, q*0, torch.ones(2, 2), torch.zeros(2), torch.zeros(2, dtype=torch.bool))
    a = model.observe(*inputs)
    for _ in range(10):
        torch.testing.assert_close(model.observe(*inputs), a)
    assert a[:, 7:36].abs().max() == 0
    assert model.pose.abs().max() == 0


def test_anneal_avoids_even_nan_truth_at_zero_and_preserves_measured_channels():
    assert hasattr(nav_learning, "policy_input")
    obs = dict(policy=torch.zeros(2, 103), oracle=torch.ones(2, 103))
    assert [nav_learning.truth_weight(i, 50) for i in (0, 25, 50, 150)] == [1., .5, 0., 0.]
    assert nav_learning.truth_weight(0, 0) == 0.
    from che_lab.core.x2_transfer import TransferNoise
    mild = TransferNoise("field", 2, "cpu", 42)
    full = TransferNoise("field", 2, "cpu", 42)
    mild.measurement_gain = .5
    sample = torch.ones(2, 3)
    torch.testing.assert_close(2 * mild.sample(sample), full.sample(sample))
    torch.testing.assert_close(mild.actuate(torch.ones(2, 29)), full.actuate(torch.ones(2, 29)))
    y = nav_learning.policy_input(obs, .5)
    assert y[0, 6] == y[0, 94] == y[0, 102] == .5
    assert y[0, :6].sum() == y[0, 7:94].sum() == y[0, 100] == 0
    assert obs["policy"].sum() == 0
    obs["oracle"].fill_(float("nan"))
    torch.testing.assert_close(nav_learning.policy_input(obs, 0), obs["policy"])


def test_privilege_can_change_value_but_cannot_change_action():
    from rsl_rl_amp.modules.nav_gtrxl import GoalVisualStudent
    assert hasattr(nav_learning, "AsymmetricValue")
    net = GoalVisualStudent().eval()
    value = nav_learning.AsymmetricValue()
    x = torch.zeros(2, x2_nav.STATE_DIM+2)
    action, baseline, _ = net(x, None, torch.zeros(2, dtype=torch.long), net.initial(2))
    privileged = torch.stack((torch.zeros(10), torch.ones(10)))
    v = value(baseline, privileged)
    assert v.shape == (2,) and v[0] != v[1]
    torch.testing.assert_close(action[0], action[1])
    v.sum().backward()
    assert all(p.grad is None for p in net.actor.parameters())


def test_realtime_sensor_packet_rejects_future_and_out_of_order_samples():
    import pytest
    from deploy.agibot_x2.x2_sensor_policy import SensorPackets
    stream = SensorPackets([3., 0.])
    args = (torch.zeros(3), torch.tensor([0., 0., -1.]), torch.zeros(29), torch.zeros(29), torch.zeros(29))
    depth = torch.ones(40, 64)
    x, image, stamp = stream.step(0, *args)
    assert x[0, 100] == -1 and stamp.item() == -1
    with pytest.raises(ValueError):
        stream.step(1, *args, depth=depth, capture_tick=2)
    x, image, stamp = stream.step(1, *args, depth=depth, capture_tick=0)
    assert image.shape == (1, 2, 48, 64) and stamp.item() == 0
    assert x[0, 100].item() == pytest.approx(.02)
    with pytest.raises(ValueError):
        stream.step(2, *args, depth=depth, capture_tick=0)
    with pytest.raises(ValueError):
        stream.step(1, *args)
    with pytest.raises(ValueError):
        stream.step(2, torch.full((3,), float("nan")), *args[1:])
