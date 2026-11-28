"""Consistency distillation on FashionMNIST (CPU). Teacher: the flow-matching post's class-conditional Tiny U-Net
continued to 7500 steps (/tmp/unet_cont.pt, code/dit/train_unet_cont.py).

Path (same as the flow-matching / score-sde posts): x_t = (1 - t) x0 + t eps, t=0 data, t=1 noise.
Teacher ODE: dx/dt = v_phi(x, t). Consistency function: f(x_t, t) = the t=0 end of the ODE trajectory through x_t.
Parameterisation (boundary condition f(x, 0) = x built in):  f_theta(x, t) = x - t * F_theta(x, t),
F_theta has the teacher's architecture and starts from the teacher's weights, so at init f_theta = one Euler step to t=0.

usage: python3 cd_fmnist.py STEPS N W TAG     (N: number of ODE intervals, W: teacher CFG scale, 1 = none)
"""
import copy, json, sys, time
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dit"))
from eval_figs import FlowUNet, load_fmnist  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
W = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
TAG = sys.argv[4] if len(sys.argv) > 4 else "cd"
BS, LR, MU = 128, 1e-4, 0.95                               # target network: theta_minus <- MU theta_minus + (1 - MU) theta
OUT = ROOT.parent / "assets" / "consistency-models"
OUT.mkdir(parents=True, exist_ok=True)


def load_teacher():
    m = FlowUNet(num_classes=10, in_channels=1, base_channels=48, time_dim=128)
    m.load_state_dict(torch.load("/tmp/unet_cont.pt")["ema"])
    return m.eval()


def consistency_fn(net, x, t, y):
    """f_theta(x, t) = x - t F_theta(x, t): equals x at t = 0 for any network output."""
    return x - t.view(-1, 1, 1, 1) * net(x, t, y)


@torch.no_grad()
def teacher_step(teacher, x, t, t_prev, y, w):
    """One Euler step of the teacher ODE from t to t_prev < t (with CFG if w != 1)."""
    if w == 1.0:
        v = teacher(x, t, y)
    else:
        null = torch.full_like(y, teacher.null_class_id)
        vc, vu = teacher(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null])).chunk(2)
        v = vu + w * (vc - vu)
    return x + (t_prev - t).view(-1, 1, 1, 1) * v


def cd_loss(student, target, teacher, x0, y, ts, w):
    B = x0.shape[0]
    n = torch.randint(0, N, (B,))                          # interval [t_n, t_{n+1}], t_0 = 0
    t_hi, t_lo = ts[n + 1], ts[n]
    z = torch.randn_like(x0)
    x_hi = (1 - t_hi).view(-1, 1, 1, 1) * x0 + t_hi.view(-1, 1, 1, 1) * z      # x_{t_{n+1}} from the forward path
    x_lo = teacher_step(teacher, x_hi, t_hi, t_lo, y, w)                       # x_hat_{t_n}: one teacher ODE step
    with torch.no_grad():
        tgt = consistency_fn(target, x_lo, t_lo, y)                            # f_{theta^-}(x_hat_{t_n}, t_n)
    return F.mse_loss(consistency_fn(student, x_hi, t_hi, y), tgt)


if __name__ == "__main__":
    x_all, y_all = load_fmnist("train"); x_all = x_all * 2 - 1
    teacher = load_teacher()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(teacher).train()
    for p in student.parameters():
        p.requires_grad_(True)
    target = copy.deepcopy(student).eval()
    for p in target.parameters():
        p.requires_grad_(False)
    ts = torch.linspace(0, 1, N + 1)
    opt = torch.optim.Adam(student.parameters(), lr=LR)
    log, t0 = [], time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(x_all), (BS,))
        loss = cd_loss(student, target, teacher, x_all[idx], y_all[idx], ts, W)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pt, ps in zip(target.parameters(), student.parameters()):
                pt.mul_(MU).add_(ps, alpha=1 - MU)
        if step % 50 == 0:
            log.append([step, loss.item()])
            print(step, round(loss.item(), 5), round(time.time() - t0), "s", flush=True)
    torch.save({"student": student.state_dict(), "target": target.state_dict(), "N": N, "W": W}, f"/tmp/cm_{TAG}.pt")
    json.dump({"loss": log, "seconds": time.time() - t0, "N": N, "W": W, "steps": STEPS},
              open(OUT / f"train_{TAG}.json", "w"))
    print("done", round(time.time() - t0), "s")
