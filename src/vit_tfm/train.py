import argparse
from datetime import datetime
from time import sleep

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.backends import cudnn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from vit_tfm.data import load_data
from vit_tfm.losses import BetaNLLLoss
from vit_tfm.model import VisionTransformer, VisionTransformerProb

# Everything that differs between the VisionTransformer and VisionTransformerProb
MODEL_SETTINGS = {
    "vit": {
        "model_class": VisionTransformer,
        "name": "ViT",
        "p": 0.01,
        "attn_p": 0.01,
        "lr": 1e-4,
        "max_norm": 0.9,
        # the reported loss is the MSE
        "metric": "loss",
        "report_mse": False,
        "scalars": {
            "train_loss": "train_loss",
            "val_loss": "val_loss",
            "loss/train": "train_loss",
            "loss/validation": "val_loss",
        },
        "step_tag": "train_loss",
        "layout": {"Plot": {"loss": ["Multiline", ["loss/train", "loss/validation"]]}},
    },
    "prob": {
        "model_class": VisionTransformerProb,
        "name": "Prob-ViT",
        "p": 0.1,
        "attn_p": 0.1,
        "lr": 1e-3,
        "max_norm": 2.0,
        # the reported loss is the Gaussian NLL
        "metric": "nll",
        "report_mse": True,
        "scalars": {
            "train_GNLL": "train_loss",
            "train_MSE": "train_mse",
            "val_GNLL": "val_loss",
            "val_MSE": "val_mse",
            "NLL/train": "train_loss",
            "NLL/val": "val_loss",
        },
        "step_tag": "train_GNLL",
        "layout": {"Plot": {"NLL": ["Multiline", ["NLL/train", "NLL/val"]]}},
    },
}


def build_losses(model_name):
    """Return the loss that is minimized and the loss that is reported."""
    if model_name == "vit":
        mse = torch.nn.MSELoss()
        return mse, mse

    beta_nll = BetaNLLLoss(beta=0.45)
    gaussian_nll = torch.nn.GaussianNLLLoss()

    def train_loss_fn(output, target):
        return beta_nll(output[:, 0:2], output[:, 2:], target)

    def eval_loss_fn(output, target):
        return gaussian_nll(output[:, 0:2], target, output[:, 2:])

    return train_loss_fn, eval_loss_fn


def execute():
    parser = argparse.ArgumentParser(description="TFM-ViT")
    # Model choice
    parser.add_argument(
        "--model",
        type=str,
        default="vit",
        choices=list(MODEL_SETTINGS),
        help="Model to train: 'vit' (MSE) or 'prob' (mean and variance, beta-NLL).",
    )
    # Training settings
    parser.add_argument(
        "--noise_percentage",
        type=float,
        default=0.005,
        help="Percentage to multiply average variance over all training displacement fields with",
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="input batch size for training"
    )
    parser.add_argument(
        "--epochs", type=int, default=5000, help="Number of epochs to train"
    )
    parser.add_argument("--patience", type=int, default=50, help="Early stopping.")
    parser.add_argument(
        "--use_cuda", action="store_true", default=True, help="Enables CUDA training"
    )
    # Optimizer settings
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="initial learning rate (default: 1e-4 for vit, 1e-3 for prob)",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0005, help="initial learning rate"
    )
    parser.add_argument(
        "--use_amp", type=bool, default=True, help="use automatic mixed precision"
    )
    # Data
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Directory containing training/ and validation/ data (see data/README.md)",
    )
    # Misc
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of data loading workers per GPU",
    )
    parser.add_argument(
        "--use_multi_task",
        type=bool,
        default=False,
        help="optimize multi-task objective",
    )
    parser.add_argument(
        "--use_pretrained_model", type=bool, default=False, help="use a ViT backbone"
    )
    parser.add_argument(
        "--continue_training",
        type=bool,
        default=False,
        help="continue training given a checkpoint",
    )

    args = parser.parse_args()
    settings = MODEL_SETTINGS[args.model]

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    cudnn.benchmark = True

    # Load data
    dataloaders = load_data(args)

    # Create model
    model = settings["model_class"](
        dspl_size=104,
        patch_size=8,
        embed_dim=128,
        depth=4,
        n_heads=4,
        mlp_ratio=1.0,
        qkv_bias=False,
        p=settings["p"],
        attn_p=settings["attn_p"],
        drop_path=0.0,
    ).float()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of model parameters to optimize: {n_params}")

    # Specify device
    if args.use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Running on device: {device}")

    # Loss and optimizer
    train_loss_fn, eval_loss_fn = build_losses(args.model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr if args.lr is not None else settings["lr"],
        weight_decay=args.weight_decay,
        amsgrad=True,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=250, gamma=0.1)
    layout = settings["layout"]

    if args.continue_training:
        NAME = ""
        writer = SummaryWriter(log_dir=f"logs_and_weights/{NAME}")
        writer.add_custom_scalars(layout)
        checkpoint = torch.load(f"logs_and_weights/{NAME}/{NAME}.pth")
        model.load_state_dict(checkpoint["final_model_weights"], strict=True)
        model.to(device)
        optimizer.load_state_dict(checkpoint["final_optimizer_state_dict"])
        event_acc = EventAccumulator(f"logs_and_weights/{NAME}")
        event_acc.Reload()
        global_step = event_acc.Scalars(tag=settings["step_tag"])[-1].step

    else:
        NAME = f"{settings['name']}_{datetime.now():%Y-%b-%d %H:%M:%S}"
        writer = SummaryWriter(log_dir=f"logs_and_weights/{NAME}")
        writer.add_custom_scalars(layout)
        global_step = 0
        checkpoint = None

    fit(
        model,
        settings,
        train_loss_fn,
        eval_loss_fn,
        dataloaders,
        optimizer,
        device,
        writer,
        NAME,
        args.epochs,
        args.patience,
        global_step,
        checkpoint=checkpoint,
        scheduler=scheduler,
    )

    writer.flush()
    writer.close()


def fit(
    model,
    settings,
    train_loss_fn,
    eval_loss_fn,
    dataloaders,
    optimizer,
    device,
    writer,
    NAME,
    max_epochs,
    patience,
    global_step,
    checkpoint=None,
    scheduler=None,
):
    metric = settings["metric"]
    best_key = f"best_val_{metric}"

    if checkpoint is not None:
        best_val = checkpoint[best_key]
        best_epoch = checkpoint["best_epoch"]
        best_model_weights = checkpoint["best_model_weights"]
    else:
        best_val = np.inf
        best_epoch = 0
        best_model_weights = None

    model.to(device)
    example_input, _ = next(iter(dataloaders["train"]))
    writer.add_graph(model, example_input.to(device))

    for epoch in range(1, max_epochs + 1):
        train_loss, train_mse = run_epoch(
            model,
            train_loss_fn,
            eval_loss_fn,
            settings["max_norm"],
            dataloaders["train"],
            device,
            epoch + global_step,
            optimizer,
            train=True,
        )
        val_loss, val_mse = run_epoch(
            model,
            train_loss_fn,
            eval_loss_fn,
            settings["max_norm"],
            dataloaders["val"],
            device,
            epoch + global_step,
            optimizer=None,
            train=False,
        )
        if scheduler is not None:
            print(f"Learning rate: {scheduler.get_last_lr()}")
            scheduler.step()

        quantities = {
            "train_loss": train_loss,
            "train_mse": train_mse,
            "val_loss": val_loss,
            "val_mse": val_mse,
        }
        for tag, quantity in settings["scalars"].items():
            writer.add_scalar(tag, quantities[quantity], epoch + global_step)

        # Save best weights.
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + global_step
            best_model_weights = model.state_dict()

        report = [f"train {metric}: {np.round(train_loss, 12)}"]
        if settings["report_mse"]:
            report.append(f"train mse: {np.round(train_mse, 12)}")
        report.append(f"val {metric}: {np.round(val_loss, 12)}")
        if settings["report_mse"]:
            report.append(f"val mse: {np.round(val_mse, 12)}")
        report += [
            f"best_val_{metric}: {np.round(best_val, 12)}",
            f"epoch: {epoch + global_step}, best_epoch: {best_epoch}",
            f"current patience: {patience - ((epoch + global_step) - best_epoch)}",
        ]
        print(
            "\n"
            f"Epoch: {epoch + global_step}/{max_epochs + global_step}"
            "\n" + "\n".join(report) + "\n"
        )

        # Early stopping.
        if patience - (epoch + global_step - best_epoch) < 0:
            break

        torch.save(
            {
                best_key: best_val,
                "best_epoch": best_epoch,
                "best_model_weights": best_model_weights,
                "final_model_weights": model.state_dict(),
                "final_optimizer_state_dict": optimizer.state_dict(),
            },
            f"logs_and_weights/{NAME}/{NAME}.pth",
        )


def run_epoch(
    model,
    train_loss_fn,
    eval_loss_fn,
    max_norm,
    dataloader,
    device,
    epoch,
    optimizer,
    train,
    iters_to_accumulate=1,
):
    """Run one epoch and return the mean reported loss and the mean MSE."""
    epoch_loss = 0.0
    epoch_mean_squared_error = 0.0
    mse = torch.nn.MSELoss()

    if train:
        # Set model to training mode
        model.train()

        if str(device) == "cuda":
            print("using cuda")
            scaler = torch.amp.GradScaler(device="cuda", enabled=True)
            with tqdm(dataloader, unit="batch") as tepoch:
                for i, (xb, yb) in enumerate(tepoch):
                    tepoch.set_description(f"Epoch {epoch}")
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)

                    with torch.autocast(
                        device_type="cuda", dtype=torch.float16, enabled=True
                    ):
                        output = model(xb)
                        loss = train_loss_fn(output, yb[:, 0:2])
                        reported_loss = eval_loss_fn(output, yb[:, 0:2])
                        mean_squared_error = mse(output[:, 0:2], yb[:, 0:2])
                        loss = loss / iters_to_accumulate

                    # Accumulates scaled gradients.
                    scaler.scale(loss).backward()

                    if (i + 1) % iters_to_accumulate == 0 or (i + 1) == len(dataloader):
                        # Gradient clipping.
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=max_norm, norm_type=2
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                    # statistics
                    epoch_loss += reported_loss.item() * xb.size(0)
                    epoch_mean_squared_error += mean_squared_error.item() * xb.size(0)

                epoch_loss /= len(dataloader.sampler)
                epoch_mean_squared_error /= len(dataloader.sampler)
                tepoch.set_postfix(loss=epoch_loss)
                sleep(0.01)
        else:
            print("using cpu")
            with tqdm(dataloader, unit="batch") as tepoch:
                for i, (xb, yb) in enumerate(tepoch):
                    tepoch.set_description(f"Epoch {epoch}")

                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)

                    with torch.autocast(device_type="cpu", enabled=True):
                        output = model(xb)
                        loss = train_loss_fn(output, yb[:, 0:2])
                        reported_loss = eval_loss_fn(output, yb[:, 0:2])
                        mean_squared_error = mse(output[:, 0:2], yb[:, 0:2])

                    # Gradient clipping.
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=max_norm, norm_type=2
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    # statistics
                    epoch_loss += reported_loss.item() * xb.size(0)
                    epoch_mean_squared_error += mean_squared_error.item() * xb.size(0)

                epoch_loss /= len(dataloader.sampler)
                epoch_mean_squared_error /= len(dataloader.sampler)
                tepoch.set_postfix(loss=epoch_loss)
                sleep(0.01)

    else:
        model.eval()
        with tqdm(dataloader, unit="batch") as tepoch:
            # Iterate over data
            for xb, yb in tepoch:
                tepoch.set_description(f"Epoch {epoch}")

                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                # forward
                with torch.set_grad_enabled(train):
                    output = model(xb, return_attention=False)
                    reported_loss = eval_loss_fn(output, yb[:, 0:2])
                    mean_squared_error = mse(output[:, 0:2], yb[:, 0:2])

                # statistics
                epoch_loss += reported_loss.item() * xb.size(0)
                epoch_mean_squared_error += mean_squared_error.item() * xb.size(0)

            epoch_loss /= len(dataloader.sampler)
            epoch_mean_squared_error /= len(dataloader.sampler)
            tepoch.set_postfix(loss=epoch_loss)
            sleep(0.01)

    return epoch_loss, epoch_mean_squared_error


if __name__ == "__main__":
    execute()
