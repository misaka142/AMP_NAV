"""Export and check a one-robot X2 policy with explicit recurrent state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core.x2_nav import TASK, STATE_DIM, applied_action
from rsl_rl_amp.modules.nav_gtrxl import EndToEndStudent, navigation_model


class PolicyStep(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.memory_type = type(policy.initial(1))
        self.register_buffer("scale", torch.tensor(get_embodiment_spec("x2", 29).active_action_scale)[None])

    def forward(self, state, image, capture_tick, reset, *cache):
        memory = self.memory_type(*cache).reset(reset)
        raw, _, memory = self.policy(state, image, capture_tick, memory)
        return (applied_action(raw, self.scale), *memory)


def samples(trace):
    if trace is not None:
        data = torch.load(trace, weights_only=True, map_location="cpu")
        image = torch.zeros(1, 2, 48, 64)
        for t, state in enumerate(data["states"]):
            if t in data["images"]:
                image = data["images"][t][None]
            yield state[None], image, data["stamps"][t:t+1], torch.tensor([t == 0]), data["actions"][t:t+1]
    # Repeated delivery, loss of a full frame, two resets and a full cache.
    g = torch.Generator().manual_seed(51)
    for t in range(232):
        reset = t in (0, 187)
        if reset:
            stamp = -1
            image = torch.zeros(1, 2, 48, 64)
        if t % 5 == 1 and t not in (16, 21, 201):
            stamp = t - 1
            image = torch.rand(1, 2, 48, 64, generator=g)
            image[:, 1] = image[:, 1] > .05
            image[:, 0] *= image[:, 1]
        state = .1 * torch.randn(1, STATE_DIM + 2, generator=g)
        angle = torch.tensor(t * .01)
        state[:, 94:97] = torch.stack((torch.tensor(3. - .014*t), angle.cos(), angle.sin()))
        state[:, 101] = angle.sin()
        state[:, 102] = angle.cos() - 1
        yield state, image, torch.tensor([stamp]), torch.tensor([reset]), None


@torch.no_grad()
def cuda_reference(checkpoint, trace, out, device, batch):
    """Replay one recorded stream at the original batch width in both CUDA math modes."""
    if not trace or batch < 1:
        raise ValueError("CUDA replay requires a trace and the original positive batch size")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = navigation_model(saved).to(device).eval()
    model.load_state_dict(saved["model"])
    scale = torch.tensor(saved["meta"]["action_scale"], device=device)[None]
    data = torch.load(trace, map_location=device, weights_only=True)
    result = dict(batch=batch, trace_sha256=sha256(trace.read_bytes()).hexdigest(),
                  checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    for tf32 in (True, False):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        memory = model.initial(batch)
        actions = []
        for t, x in enumerate(data["states"]):
            frame = data["images"].get(t)
            image = frame.repeat(batch, 1, 1, 1) if frame is not None else None
            raw, _, memory = model(x.repeat(batch, 1), image, data["stamps"][t].repeat(batch), memory)
            actions.append(applied_action(raw, scale)[0])
        result["tf32" if tf32 else "fp32"] = torch.stack(actions).cpu()
    torch.testing.assert_close(result["tf32"], data["actions"].cpu(), atol=.001, rtol=0.)
    out.mkdir(exist_ok=True, parents=True)
    torch.save(result, out / "cuda_replay.pt")


@torch.no_grad()
def export(checkpoint, out, trace=None, reference=None):
    import onnx
    import onnxruntime as ort
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cuda = None
    if reference:
        cuda = torch.load(reference, map_location="cpu", weights_only=True)
        if (not trace or cuda["trace_sha256"] != sha256(trace.read_bytes()).hexdigest()
                or cuda["checkpoint_sha256"] != sha256(checkpoint.read_bytes()).hexdigest()):
            raise ValueError("Replay must match both checkpoint and trace")
    meta = saved["meta"]
    spec = get_embodiment_spec("x2", 29)
    if meta["task"] != TASK or list(meta["joints"]) != list(spec.active_joint_names):
        raise ValueError("Expected the 29 joint X2 navigation checkpoint")
    np.testing.assert_allclose(meta["action_scale"], spec.active_action_scale)
    model = navigation_model(saved)
    model.load_state_dict(saved["model"])
    step = PolicyStep(model).eval()
    out.mkdir(parents=True, exist_ok=True)
    file = out / "x2_nav.onnx"
    ref = model.initial(1)
    input_names = ["state", "image", "capture_tick", "reset", *ref._fields]
    output_names = ["action", *["next_" + name for name in ref._fields]]
    first = next(samples(trace))[:4]
    torch.onnx.export(step, (*first, *ref), file, input_names=input_names, output_names=output_names,
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(file))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])
    runtime = [x.numpy() for x in ref]
    if [v.name for v in session.get_inputs()] != input_names:
        raise ValueError("Missing or unexpected policy inputs in ONNX")
    errors = dict.fromkeys(output_names, 0.)
    recorded_error = 0.
    fp32_error = 0.
    tf32_error = 0.
    n = n_trace = 0
    for *packet, recorded in samples(trace):
        action, *ref = step(*packet, *ref)
        inputs = [x.numpy() for x in packet] + runtime
        predicted, *runtime = session.run(None, dict(zip(input_names, inputs)))
        for name, a, b in zip(output_names, (action, *ref), (predicted, *runtime)):
            err = float(np.max(np.abs(a.numpy() - b)))
            errors[name] = max(errors[name], err)
            if not np.isfinite(err) or err > 1e-4:
                raise ValueError(f"Mismatch at tick {n} for {name}, max absolute error {err}")
        if recorded is not None:
            n_trace += 1
            if cuda is not None:
                tf = cuda["tf32"][n:n+1]
                fp = cuda["fp32"][n:n+1]
                torch.testing.assert_close(tf, recorded, atol=.001, rtol=0.)
                torch.testing.assert_close(fp, action, atol=.001, rtol=0.)
                tf32_error = max(tf32_error, float((tf - recorded).abs().max()))
                fp32_error = max(fp32_error, float((fp - action).abs().max()))
            recorded_error = max(recorded_error, float((recorded - action).abs().max()))
        n += 1
    if cuda is None and recorded_error > 1e-3:
        raise ValueError(f"Recorded controller mismatch {recorded_error}")
    report = dict(ticks=n, recorded_ticks=n_trace, max_absolute_errors=errors,
                  recorded_action_max_error=recorded_error)
    if cuda is not None:
        report.update(cuda_tf32_vs_recorded=tf32_error, cuda_fp32_vs_cpu=fp32_error,
                      trace_sha256=cuda["trace_sha256"], original_batch=cuda["batch"])
    signature = {v.name: [v.type, v.shape] for v in session.get_inputs()}
    info = dict(meta, step_inputs=signature, step_outputs=output_names, batch=1,
                model_type=type(model).__name__, end_to_end=isinstance(model, EndToEndStudent),
                initial="all zeros except stamp=-1, reset before first step of each episode",
                image_input="normalized axial depth and validity, repeat the capture tick on stale frames",
                outputs="clipped normalized actions, target=default_position + action_scale * action",
                checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                onnx_sha256=sha256(file.read_bytes()).hexdigest(), verification=report)
    (out / "x2_nav.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--cuda_replay", help="Produce reference tensors on this CUDA device instead of exporting")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--reference", type=Path, help="Matching cuda_replay.pt for a TF32 recording")
    args = parser.parse_args()
    if args.cuda_replay:
        cuda_reference(args.student, args.trace, args.output, args.cuda_replay, args.batch)
    else:
        export(args.student, args.output, args.trace, args.reference)
