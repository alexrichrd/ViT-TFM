import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def load_data(args):
    # Prepare training and validation dataset
    # Train
    dspl_train_sets = np.array(
        h5py.File(f"{args.data_dir}/training/allDisplacements.h5", "r")["dspl"],
        dtype="float32",
    )
    dspl_train_full = np.moveaxis(
        np.concatenate(
            [dspl_train_sets[i] for i in range(dspl_train_sets.shape[0])], axis=0
        ),
        3,
        1,
    )
    del dspl_train_sets

    sigma_bar = args.noise_percentage * np.mean(np.var(dspl_train_full, axis=(1, 2, 3)))
    print(f"percentage for noise level: {args.noise_percentage}")
    print(f"sigma_bar: {sigma_bar}")
    cov = [[sigma_bar, 0], [0, sigma_bar]]
    for i, x in tqdm(enumerate(dspl_train_full), desc="noised"):
        noise = np.transpose(
            np.random.default_rng().multivariate_normal(
                mean=[0, 0], cov=cov, size=(104, 104)
            )
        )
        dspl_train_full[i] = x + noise
    X_train = torch.from_numpy(dspl_train_full).float()
    del dspl_train_full
    print(f"X_train_full.shape is {X_train.shape}")

    trac_train_sets = np.array(
        h5py.File(f"{args.data_dir}/training/allTractions.h5", "r")["trac"],
        dtype="float32",
    )
    trac_train_full = np.moveaxis(
        np.concatenate(
            [trac_train_sets[i] for i in range(trac_train_sets.shape[0])], axis=0
        ),
        3,
        1,
    )
    Y_train = torch.from_numpy(trac_train_full).float()
    del trac_train_sets
    train_dataset = TensorDataset(X_train.float(), Y_train)
    del X_train, Y_train
    print("Train set ready")

    # Val
    dspl_val_sets = np.array(
        h5py.File(f"{args.data_dir}/validation/allDisplacements.h5", "r")["dspl"],
        dtype="float32",
    )
    dspl_val_full = np.moveaxis(
        np.concatenate(
            [dspl_val_sets[i] for i in range(dspl_val_sets.shape[0])], axis=0
        ),
        3,
        1,
    )
    del dspl_val_sets
    sigma_bar_val = args.noise_percentage * np.mean(
        np.var(dspl_val_full, axis=(1, 2, 3))
    )
    print(f"percentage for noise level: {args.noise_percentage}")
    print(f"sigma_bar_val: {sigma_bar_val}")
    cov = [[sigma_bar_val, 0], [0, sigma_bar_val]]
    for i, x in tqdm(enumerate(dspl_val_full), desc="noised"):
        noise = np.transpose(
            np.random.default_rng().multivariate_normal(
                mean=[0, 0], cov=cov, size=(104, 104)
            )
        )
        dspl_val_full[i] = x + noise
    X_val = torch.from_numpy(dspl_val_full).float()
    del dspl_val_full

    trac_val_sets = np.array(
        h5py.File(f"{args.data_dir}/validation/allTractions.h5", "r")["trac"],
        dtype="float32",
    )
    trac_val_full = np.moveaxis(
        np.concatenate(
            [trac_val_sets[i] for i in range(trac_val_sets.shape[0])], axis=0
        ),
        3,
        1,
    )
    del trac_val_sets
    Y_val = torch.from_numpy(trac_val_full).float()
    del trac_val_full
    val_dataset = TensorDataset(X_val.float(), Y_val)
    del X_val, Y_val

    dataloader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.use_cuda and torch.cuda.is_available(),
        "shuffle": True,
    }
    dataloaders = {
        "train": DataLoader(
            train_dataset, batch_size=args.batch_size, **dataloader_kwargs
        ),
        "val": DataLoader(val_dataset, batch_size=args.batch_size, **dataloader_kwargs),
    }

    return dataloaders
