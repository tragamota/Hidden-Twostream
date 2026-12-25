import argparse
from importlib.util import find_spec
import json
import os
import sys

sys.path.append(os.path.abspath(os.getcwd()))

import torchvision.transforms.v2 as T
import pandas as pd
import torch

from os import path

from torch.utils.data import DataLoader
from torchinfo import summary
from tqdm import tqdm

if __package__:
    from .Loss import MotionNetLoss
    from .MotionNet import TinyMotionNet, MotionNet
else:
    from Loss import MotionNetLoss
    from MotionNet import TinyMotionNet, MotionNet
from datasets.UFC101 import UFC101, ConsecutiveVideoSampler


def multiscale_loss(model, loss_fn, images, loss_params, bf16):
    # Keep flow scaling, warping and all reconstruction losses in FP32.
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=bf16):
        predictions = model(images)

    return sum(
        weight * loss_fn(images, flow.float() * scale)
        for flow, weight, scale in zip(
            predictions, loss_params["loss_weights"], loss_params["flow_scales"], strict=True
        )
    )


def train_epoch(epoch_info, dataloader, model, loss_fn, optimizer, loss_params, device,
                *, bf16=False, channels_last=False, log_every=20, loss_step=multiscale_loss):
    model.train()
    running_loss = torch.zeros((), device=device)
    memory_format = torch.channels_last if channels_last else torch.contiguous_format
    desc = f"Training Epoch {epoch_info[0]}/{epoch_info[1]}"

    with tqdm(dataloader, desc=desc, dynamic_ncols=True, leave=False) as pbar:
        for step, (images, _) in enumerate(pbar, 1):
            images = images.to(device, non_blocking=True, memory_format=memory_format)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_step(model, loss_fn, images, loss_params, bf16)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach()

            if step % log_every == 0 or step == len(dataloader):
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                norm = torch.nn.utils.get_total_norm(grads, foreach=True)
                pbar.set_postfix({"Batch Loss": f"{loss.item():.4f}", "Gradient norm": f"{norm.item():.6f}"})

    return (running_loss / len(dataloader)).item()


def main(args):
    os.makedirs(args.output, exist_ok=True)

    device = torch.device(args.device)
    cuda = device.type == "cuda"

    channels_last = cuda if args.channels_last is None else args.channels_last
    bf16 = args.bf16

    if bf16 is None:
        bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)

    backend = args.compile

    if backend == "auto":
        backend = "inductor"
        if cuda and find_spec("triton") is None:
            print("Triton unavailable on CUDA. Using aot_eager for graph capture without kernel fusion.")
            backend = "aot_eager"

    print(f"device={device} bf16={bf16} channels_last={channels_last} compile={backend}")

    sampler = ConsecutiveVideoSampler(num_samples=11, min_stride=1, max_stride=1)

    with open(path.join(args.dir, 'manifest.json'), "r") as f:
        df = pd.DataFrame(json.load(f)["train"], columns=["path", "label"])

    train_data = UFC101(df, args.dir, sampler=sampler, transform=T.Compose([
        T.Resize((224, 224)),
        T.ConvertImageDtype(torch.float32),
    ]), decoder_threads=args.decoder_threads)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=cuda,
    )

    if args.tiny:
        model = TinyMotionNet()

        flow_scales = [0.625, 1.25, 2.5]
        loss_weights = [0.04, 0.02, 0.01]
    else:
        model = MotionNet()

        flow_scales = [10.0, 5.0, 2.5, 1.25, 0.625]
        loss_weights = [0.16, 0.08, 0.04, 0.02, 0.01]

    loss_params = {
        "loss_weights": loss_weights,
        "flow_scales": flow_scales
    }

    model = model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    summary(model, (1, 33, 224, 224), device=device, row_settings=("ascii_only", "depth"))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = MotionNetLoss().to(device)
    loss_step = torch.compile(multiscale_loss, backend=backend) if backend else multiscale_loss

    for epoch in range(args.epochs):
        train_loss = train_epoch(
            (epoch + 1, args.epochs), train_loader, model, loss_fn, optimizer, loss_params, device,
            bf16=bf16, channels_last=channels_last, log_every=args.log_every, loss_step=loss_step,
        )
        print(f"Epoch {epoch + 1}/{args.epochs} - Train Loss: {train_loss:.4f}", flush=True)

    torch.save(model.state_dict(), path.join(args.output, "last.pt"))

    print(f"Training complete. Model saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train MotionNet for unsupervised learning')

    parser.add_argument('--dir', help='Directory of data', required=True, type=str)
    parser.add_argument('--epochs', help='Number of epochs', default=50, type=int)
    parser.add_argument('--seed', help='Seed for random number generator', default=42, type=int)
    parser.add_argument('--batch', help='Batch size', default=16, type=int)
    parser.add_argument('--lr', help='Learning rate', default=3.2e-5, type=float)
    parser.add_argument('--workers', help='Number of data loading workers', default=6, type=int)
    parser.add_argument("--tiny", action='store_true', help="Use tiny motionnet", default=False)
    parser.add_argument('--output', help='Output directory of model', required=True, type=str)
    parser.add_argument("--device", default="cuda", help="Device to use for training. Default: cuda:0.")

    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="Use BF16 for the model on supported CUDA GPUs by default")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=None,
                        help="Use channels-last model and input layout (default on CUDA)")
    parser.add_argument("--compile", nargs="?", const="auto", metavar="BACKEND",
                        help="Compile model and loss together (Inductor, or aot_eager on CUDA without Triton)")
    parser.add_argument("--log-every", type=int, default=20, help="Report loss and gradient norm every N batches")
    parser.add_argument("--decoder-threads", type=int, default=1, help="FFmpeg threads per data worker")
    args = parser.parse_args()
    if args.log_every < 1 or args.decoder_threads < 1:
        parser.error("--log-every and --decoder-threads must be positive")
    main(args)
