# U-Net of Kratz et al., based on train_unet.py from https://gitlab.tu-dortmund.de/cmt/kierfeld/mltfm
# and adapted to the data of this repo.
import pickle
from datetime import datetime

import h5py
import numpy as np
import tensorflow as tf
import tqdm
from keras import mixed_precision
from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from keras.layers import (
    Activation,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Conv2DTranspose,
    Dropout,
    Input,
    LeakyReLU,
    MaxPooling2D,
)
from keras.losses import MeanSquaredError
from keras.models import Model
from keras.optimizers import Adagrad


def conv2d_block(
    input_tensor,
    n_filters,
    kernel_size=3,
    batchnorm=True,
    padding="same",
    activation="LeakyReLU",
):
    x = Conv2D(
        filters=n_filters,
        kernel_size=(kernel_size, kernel_size),
        kernel_initializer="he_normal",
        padding=padding,
    )(input_tensor)
    if batchnorm:
        x = BatchNormalization()(x)
    if activation == "sigmoid":
        x = Activation("sigmoid")(x)
        print("First Layer Sigmoid")
    else:
        x = LeakyReLU(alpha=0.3)(x)

    x = Conv2D(
        filters=n_filters,
        kernel_size=(kernel_size, kernel_size),
        kernel_initializer="he_normal",
        padding=padding,
    )(input_tensor)
    if batchnorm:
        x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.3)(x)

    return x


def get_unet(input_img, n_filters=10, dropout=0.1, batchnorm=True):
    c1 = conv2d_block(
        input_img,
        n_filters * 1,
        kernel_size=3,
        batchnorm=batchnorm,
        activation="sigmoid",
    )
    p1 = MaxPooling2D((2, 2))(c1)
    p1 = Dropout(dropout)(p1)

    c2 = conv2d_block(p1, n_filters * 2, kernel_size=3, batchnorm=batchnorm)
    p2 = MaxPooling2D((2, 2))(c2)
    p2 = Dropout(dropout)(p2)

    c3 = conv2d_block(p2, n_filters * 4, kernel_size=3, batchnorm=batchnorm)
    p3 = MaxPooling2D((2, 2))(c3)
    p3 = Dropout(dropout)(p3)

    c5 = conv2d_block(p3, n_filters=n_filters * 16, kernel_size=3, batchnorm=batchnorm)

    u7 = Conv2DTranspose(n_filters * 4, (4, 4), strides=(2, 2), padding="same")(c5)
    u7 = Concatenate(axis=3)([u7, c3])
    u7 = Dropout(dropout)(u7)
    c7 = conv2d_block(u7, n_filters * 4, kernel_size=3, batchnorm=batchnorm)

    u8 = Conv2DTranspose(n_filters * 2, (4, 4), strides=(2, 2), padding="same")(c7)
    u8 = Concatenate(axis=3)([u8, c2])
    u8 = Dropout(dropout)(u8)
    c8 = conv2d_block(u8, n_filters * 2, kernel_size=3, batchnorm=batchnorm)

    u9 = Conv2DTranspose(n_filters * 1, (4, 4), strides=(2, 2), padding="same")(c8)
    u9 = Concatenate(axis=3)([u9, c1])
    u9 = Dropout(dropout)(u9)
    c9 = conv2d_block(u9, n_filters * 1, kernel_size=3, batchnorm=batchnorm)

    outputs = Conv2D(2, (1, 1), activation="linear")(c9)
    model = Model(inputs=[input_img], outputs=[outputs])
    return model


# Prepare training and validation dataset
# Train
np.random.seed(1)
tf.random.set_seed(1)
noise_percentage = 0.005

with tf.device("CPU"):
    dspl_train = np.array(
        h5py.File("data/training/allDisplacements.h5", "r")["dspl"], dtype="float32"
    )
    dspl_train_full = np.moveaxis(
        np.concatenate([dspl_train[i] for i in range(dspl_train.shape[0])], axis=0),
        3,
        1,
    )
    del dspl_train

    sigma_bar = noise_percentage * np.mean(np.var(dspl_train_full, axis=(1, 2, 3)))
    print(f"percentage for noise level: {noise_percentage}")
    print(f"sigma_bar: {sigma_bar}")
    cov = [[sigma_bar, 0], [0, sigma_bar]]
    for i, x in tqdm.tqdm(enumerate(dspl_train_full), desc="noised"):
        noise = np.transpose(
            np.random.default_rng().multivariate_normal(
                mean=[0, 0], cov=cov, size=(104, 104)
            )
        )
        dspl_train_full[i] = x + noise
    X_train = np.moveaxis(dspl_train_full, 1, 3)
    print(f"X_train_full.shape is {X_train.shape}")

    trac_train = np.array(
        h5py.File("data/training/allTractions.h5", "r")["trac"], dtype="float32"
    )
    trac_train_full = np.moveaxis(
        np.concatenate([trac_train[i] for i in range(trac_train.shape[0])], axis=0),
        3,
        1,
    )
    del trac_train
    Y_train = np.moveaxis(trac_train_full, 1, 3)
    print(f"Y_train_full.shape is {Y_train.shape}")

    dspl_val = np.array(
        h5py.File("data/validation/allDisplacements.h5", "r")["dspl"], dtype="float32"
    )
    trac_val = np.array(
        h5py.File("data/validation/allTractions.h5", "r")["trac"], dtype="float32"
    )
    dspl_val_full = np.moveaxis(
        np.concatenate([dspl_val[i] for i in range(dspl_val.shape[0])], axis=0), 3, 1
    )
    del dspl_val
    trac_val_full = np.moveaxis(
        np.concatenate([trac_val[i] for i in range(trac_val.shape[0])], axis=0), 3, 1
    )
    del trac_val

    sigma_bar_val = noise_percentage * np.mean(np.var(dspl_val_full, axis=(1, 2, 3)))
    print(f"percentage for noise level: {noise_percentage}")
    print(f"sigma_bar_val: {sigma_bar_val}")
    cov = [[sigma_bar_val, 0], [0, sigma_bar_val]]
    for i, x in tqdm.tqdm(enumerate(dspl_val_full), desc="noised"):
        noise = np.transpose(
            np.random.default_rng().multivariate_normal(
                mean=[0, 0], cov=cov, size=(104, 104)
            )
        )
        dspl_val_full[i] = x + noise
    X_val = np.moveaxis(dspl_val_full, 1, 3)
    Y_val = np.moveaxis(trac_val_full, 1, 3)
    print(f"_val.shape is {Y_val.shape}")

input_img = Input(shape=(104, 104, 2))
unet = get_unet(input_img)
config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)

policy = mixed_precision.Policy("mixed_float16")
mixed_precision.set_global_policy(policy)

with tf.device("CPU"):
    train = tf.data.Dataset.from_tensor_slices((X_train, Y_train[:, :, :, 0:2]))
    train = train.shuffle(buffer_size=2 * 132)
    train = train.batch(batch_size=132)
    validate = tf.data.Dataset.from_tensor_slices((X_val, Y_val[:, :, :, 0:2])).batch(
        batch_size=132
    )

unet.compile(optimizer=Adagrad(), loss=MeanSquaredError())
print(unet.summary())

checkpoint_filepath = (
    f"CNN_noisy_final-{datetime.now():%Y-%b-%d %H:%M:%S}_checkpoint.h5"
)
model_checkpoint_callback = ModelCheckpoint(
    filepath=checkpoint_filepath, monitor="val_loss", save_best_only=True
)
early_stopping = EarlyStopping(monitor="val_loss", patience=50, verbose=1)

history = unet.fit(
    train,
    epochs=5000,
    batch_size=132,
    shuffle=True,
    validation_data=validate,
    callbacks=[model_checkpoint_callback, TensorBoard(log_dir="logs"), early_stopping],
)

with open("history.pkl", "wb") as f:
    pickle.dump(history.history, f, pickle.HIGHEST_PROTOCOL)

NAME = f"CNN_noisy-{datetime.now():%Y-%b-%d %H:%M:%S}"
unet.save(f"{NAME}.h5")
