import keras


class _Conv2DTranspose(keras.layers.Conv2DTranspose):
    # The CNN was saved with Keras 2, whose Conv2DTranspose config contains a groups entry
    # that Keras 3 does not accept.
    def __init__(self, *args, groups=1, **kwargs):
        super().__init__(*args, **kwargs)


def load_cnn(path):
    """
    Load the CNN baseline (trained with baselines/cnn/train_network.py).
    """
    return keras.models.load_model(
        path, compile=False, custom_objects={"Conv2DTranspose": _Conv2DTranspose}
    )
