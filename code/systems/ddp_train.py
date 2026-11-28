"""Minimal DDP training loop. Runs on CPU with the gloo backend, or on GPUs with nccl.

  torchrun --nproc_per_node=2 ddp_train.py          # 2 processes on this machine
  # 2 machines x 8 GPUs (run on each machine, node_rank 0 / 1):
  # torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=10.0.0.1 --master_port=29500 ddp_train.py

At the end rank 0 compares the weights with single-process training on the full batch
(same data, same init): they agree up to float rounding, which is the whole point of DDP.
"""
import os
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import TensorDataset, DataLoader, DistributedSampler


def make_model():
    torch.manual_seed(0)                                  # same init on every rank
    return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 1))


def main():
    use_cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_cuda else "gloo")      # reads RANK, WORLD_SIZE, MASTER_ADDR from torchrun
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)

    g = torch.Generator().manual_seed(1)
    X, Y = torch.randn(512, 20, generator=g), torch.randn(512, 1, generator=g)
    ds = TensorDataset(X, Y)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=False)   # each rank: 1/world of the data
    loader = DataLoader(ds, batch_size=64 // world, sampler=sampler)                 # global batch stays 64

    model = DDP(make_model().to(device), device_ids=[local_rank] if use_cuda else None)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for epoch in range(2):
        sampler.set_epoch(epoch)                          # reshuffles differently each epoch (when shuffle=True)
        for x, y in loader:
            loss = F.mse_loss(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()                               # DDP all-reduces (averages) gradients here
            opt.step()

    if rank == 0:                                         # reference: one process, global batch 64
        ref = make_model(); ropt = torch.optim.SGD(ref.parameters(), lr=0.1)
        for epoch in range(2):
            for i in range(0, 512, 64):
                idx = torch.cat([torch.arange(r, 512, world)[i // world:(i + 64) // world] for r in range(world)])
                l = F.mse_loss(ref(X[idx]), Y[idx]); ropt.zero_grad(); l.backward(); ropt.step()
        diff = max((a.cpu() - b).abs().max().item() for a, b in zip(model.module.parameters(), ref.parameters()))
        print(f"world={world}: max |DDP - single process| = {diff:.2e}")
        torch.save(model.module.state_dict(), "/tmp/ddp_ckpt.pt")   # save from rank 0 only, unwrap .module
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
