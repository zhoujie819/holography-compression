"""Compare both encoders on identical SLM fields and time paired GPU runs."""
import argparse
import statistics
import torch
import core
from fast_net2 import FastNet2
from phase_mapping import phase_to_gray


def measure(calls, repeats):
    for _ in range(6):
        for call in calls:
            call()
    torch.cuda.synchronize()
    samples = [[] for _ in calls]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(repeats):
        for offset in range(len(calls)):
            j = (i + offset) % len(calls)
            events[0].record()
            calls[j]()
            events[1].record()
            events[1].synchronize()
            samples[j].append(events[0].elapsed_time(events[1]))
    return [round(statistics.median(s), 4) for s in samples]


@torch.inference_mode()
def check(name, role, repeats, fused=False):
    cfg = core.config(name)
    net = core.create(cfg, 'cuda').eval().requires_grad_(False)
    core.load(net, core.ROOT / 'weights' / f'{name}_{role}.pth')
    pf, pb = core.propagators(cfg, 'cuda')
    original = net.final_phase_only
    fast = FastNet2(original).eval()
    variants = {'original': original, 'planar': fast}
    if fused:
        from fused_net2 import FusedNet2
        variants['fused'] = FusedNet2(original).eval()
    print(name, role, flush=True)
    def generate(encoder):
        net.final_phase_only = encoder
        return net(target, pf)
    for path in core.images(core.ROOT / 'examples'):
        target = core.target(path, cfg)[None].cuda()
        phase = net.initial_phase(target)
        field = pf.propagate(torch.complex(target * phase.cos(), target * phase.sin()))
        with torch.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=False):
            torch.testing.assert_close(fast(field), original(field), rtol=0, atol=0)
        ref = original(field)
        for label, encoder in variants.items():
            if encoder is original:
                continue
            out = encoder(field)
            diff = out - ref
            error = torch.atan2(diff.sin(), diff.cos()).abs()
            changed = (phase_to_gray(out) != phase_to_gray(ref)).sum().item()
            scores = [float(core.utils.psnr(core.crop(core.amplitude(p, pb), cfg),
                                           core.crop(target, cfg))) for p in (ref, out)]
            print(path.stem, label, 'phase max/mean', error.max().item(), error.mean().item(),
                  'changed gray pixels', changed, 'PSNR', scores, flush=True)
            assert error.max() < 1e-4 and abs(scores[0] - scores[1]) < 0.001
    print('order:', list(variants), flush=True)
    calls = [lambda m=m: m(field) for m in variants.values()]
    print('net2 ms', measure(calls, repeats), flush=True)
    calls = [lambda m=m: generate(m) for m in variants.values()]
    print('full ms', measure(calls, repeats), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=core.MODELS, default=core.MODELS[0])
    parser.add_argument('--role', choices=['baseline', 'ours'], default='baseline')
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--fused-net2', action='store_true')
    args = parser.parse_args()
    core.setup()
    check(args.model, args.role, args.repeats, args.fused_net2)
