"""Mixed geometry, replayable disturbances and depth-driven navigation."""
import sys
from pathlib import Path

import numpy as np
import torch

for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / pkg))

from che_lab.core.x2_nav import course_layout, depth_channels
from che_lab.core import x2_corridor as courses
from rsl_rl_amp.modules import nav_gtrxl as nav


def test_recovery_needs_a_push_continuous_balance_progress_and_completion():
    from che_lab.core.x2_transfer import PushRecovery
    meter = PushRecovery()
    for _ in range(20):
        meter.step(True, 3.)
    assert meter.report(True)["post_push_success"] is None
    meter.start(3.)
    for _ in range(14):
        meter.step(True, 2.9)
    meter.step(False, 2.8)
    for _ in range(14):
        meter.step(True, 2.9)
    assert meter.report(True)["recovery_s"] is None
    meter.step(True, 2.9)
    report = meter.report(True)
    assert report["recovery_s"] == .6 and report["unstable_ticks_1s"] == 1
    assert not report["post_push_success"] and report["recovery_progress_s"] is None
    meter.step(True, 2.75)
    assert meter.report(True)["recovery_progress_s"] == .62
    assert meter.report(True)["post_push_success"]
    assert not meter.report(False)["post_push_success"]


def test_balance_window_can_be_maintained_without_losing_balance():
    from che_lab.core.x2_transfer import PushRecovery
    meter = PushRecovery()
    meter.start(2.)
    for _ in range(50):
        meter.step(True, 1.7)
    meter.step(False, 1.7)
    report = meter.report(True)
    assert report["unstable_ticks_1s"] == 0
    assert report["recovery_s"] == .3 and report["push_applied"]
    assert report["post_push_success"]


def test_late_instability_needs_a_fresh_stable_window():
    from che_lab.core.x2_transfer import PushRecovery
    meter = PushRecovery()
    meter.start(2.)
    for _ in range(20):
        meter.step(True, 1.7)
    assert meter.report(True)["rebalanced_at_s"] is None
    meter.step(False, 1.7)
    for _ in range(14):
        meter.step(True, 1.65)
    assert not meter.report(True)["post_push_success"]
    meter.step(True, 1.65)
    report = meter.report(True)
    assert report["post_push_success"] and report["recovery_s"] == .30
    assert report["rebalanced_at_s"] == .72 and report["recovery_progress_s"] == .72


def test_mixed_layout_balances_permutations_and_repeats():
    layout = course_layout("mixed", 48, 110)
    np.testing.assert_array_equal(layout, course_layout("mixed", 48, 110))
    orders = [courses.route_name(row) for row in layout]
    assert len(set(o[:3] for o in orders)) == 6
    assert any(o.endswith("PP") for o in orders)
    assert np.ptp(layout[:, 8]) > .15 and np.ptp(layout[:, 1]) > .3


def test_mixed_meter_scores_repeated_posts_and_resets():
    layout = torch.tensor([[17.,0.,0.,9.,.15,1.7,1.16,5.8,.09,14.,-.1]])
    m = courses.MixedMeter(layout,.48)
    def step(x,y=0.,h=.64,yaw=0.):
        base = torch.tensor([[x,y,h]])
        return m.step(base,base+torch.tensor([0.,0.,.5]),base[:,0]-.20,torch.tensor([yaw])).item()
    assert not step(17.)
    for x,y,h,yaw in [(1.7,0.,.48,0.),(2.9,0.,.64,0.),(5.8,.09,.64,-1.57),
                      (6.6,.09,.64,-1.57),(7.5,.09,.64,0.),(9.,-.6,.64,0.),(10.,-.6,.64,0.)]:
        assert not step(x,y,h,yaw)
    assert not step(14.,.6)
    assert step(15.) and m.stage.item()==8
    m.reset(torch.tensor([0]))
    assert not step(17.)


def test_transfer_noise_is_repeatable_bounded_and_preserves_invalid_depth():
    from che_lab.core.x2_transfer import TransferNoise
    raw = torch.full((2,40,64),2.)
    raw[:,:,0]=0.
    raw[:,:,1]=float('inf')
    a,b=[TransferNoise('field',2,'cpu',43) for _ in range(2)]
    z=a.depth(raw)
    torch.testing.assert_close(z,b.depth(raw))
    assert not depth_channels(z)[:,1,:,:2].any()
    assert (z[:,:,2:]-2.).std()>.003 and a.delay==2
    q = torch.ones(2,29)
    r = a.actuate(q)
    assert (r>0).all() and (r<1).all()
    a.reset(torch.tensor([1]))
    follow=a.actuate(q)
    torch.testing.assert_close(follow[1],r[1])
    assert (follow[0]>r[0]).all()
    a0=TransferNoise('field',1,'cpu',44)
    torch.testing.assert_close(a.params[1],a0.params[0])


@torch.no_grad()
def test_visual_offset_and_unknown_depth_brake():
    assert hasattr(nav,"RobustStudent")
    net=nav.RobustStudent.transfer(nav.CorridorStudent()).eval()
    assert isinstance(nav.navigation_model({'model':net.state_dict()}),nav.RobustStudent)
    obs=torch.zeros(2,103)
    obs[:,94]=8.
    obs[:,95]=1.
    z=torch.full((2,40,64),2.1)
    z[0,:,26:34]=0.
    z[1,:,30:38]=0.
    _,_,m=net(obs,depth_channels(z),torch.zeros(2,dtype=torch.long),net.initial(2))
    assert m.landmark[:,0].eq(3).all()
    assert m.landmark[0,3]>.04 and m.landmark[1,3]<-.04
    stale=obs.clone()
    stale[:,100]=.7
    a=net(obs,None,m.stamp,m)[0]
    b=net(stale,None,m.stamp,m)[0]
    assert not torch.allclose(a,b)


def test_oblique_beam_does_not_latch_as_a_post():
    net=nav.RobustStudent()
    obs=torch.zeros(2,103)
    obs[:,94:96]=torch.tensor([9.,1.])
    z=torch.zeros(2,40,64)
    z[0,3:8,22:43]=1.95
    z[0,3:8,22:32]=1.8
    z[1,:18,27:33]=1.8
    mark=net.observe_landmark(obs,depth_channels(z),torch.tensor([5,5]),net.initial(2),obs[:,94])
    assert mark[:,0].tolist()==[2.,-1.]


def test_keep_door_estimate_when_turning_sideways():
    net = nav.RobustStudent()
    obs = torch.zeros(1,103)
    obs[:,94:96] = torch.tensor([7.,1.])
    obs[:,101] = -.21
    z = torch.full((1,40,64),2.)
    z[:,:,29:35] = 0.
    memory = net.initial(1)
    memory.landmark[0] = torch.tensor([3.,4.,0.,.07])
    mark = net.observe_landmark(obs, depth_channels(z), torch.tensor([5]), memory, obs[:,94])
    torch.testing.assert_close(mark, memory.landmark)


def test_stale_depth_uses_ankle_feedback_even_far_from_goal():
    net = nav.RobustStudent()
    state = torch.zeros(2,103)
    state[:,3] = .22
    state[:,95] = 1.
    state[:,100] = .8
    state[0,94] = 15.
    memory = net.initial(2)
    with torch.no_grad():
        net.adaptation.weight.zero_()
        action = net(state, None, memory.stamp, memory)[0]
    torch.testing.assert_close(action[0], action[1])
    # A sudden stop at walking speed can exceed the usual 0.12 rad correction.
    state[:,3] = .32
    assert nav.ankle_brake(state, torch.tensor([True,False]))[0] > .12
