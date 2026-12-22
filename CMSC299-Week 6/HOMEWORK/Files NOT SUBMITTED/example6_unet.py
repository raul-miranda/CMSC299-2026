"""CMSC299 - Part B, Example 6: Simplified U-Net architecture.
Task 6A: Build and summarize a U-Net using TensorFlow/Keras.
No training data or model fitting is required.
"""

try:
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Concatenate
except ImportError as error:
    raise SystemExit(
        "TensorFlow is not available in this Python environment.\n"
        "First check: python -m pip show tensorflow keras\n"
        "Do not reinstall PyTorch; TensorFlow is a separate library."
    ) from error


def build_unet(input_shape=(128, 128, 3), num_classes=1):
    """Build a simplified U-Net for binary or multiclass segmentation.

    Args:
        input_shape: (height, width, channels); dimensions divisible by 4.
        num_classes: 1 for binary segmentation, or >1 for multiclass.

    Returns:
        model: Keras Model.
    """
    height, width, channels = input_shape
    if height % 4 != 0 or width % 4 != 0:
        raise ValueError("Input height and width must be divisible by 4")
    if num_classes < 1:
        raise ValueError("num_classes must be at least 1")

    inputs = Input(shape=input_shape, name="input_image")

    # TASK 6A - ENCODER: two convolution blocks followed by pooling.
    # Encoder block 1: 128x128 -> 64x64, 32 filters.
    c1 = Conv2D(32, 3, activation="relu", padding="same")(inputs)
    c1 = Conv2D(32, 3, activation="relu", padding="same")(c1)
    p1 = MaxPooling2D(pool_size=(2, 2))(c1)

    # Encoder block 2: 64x64 -> 32x32, 64 filters.
    c2 = Conv2D(64, 3, activation="relu", padding="same")(p1)
    c2 = Conv2D(64, 3, activation="relu", padding="same")(c2)
    p2 = MaxPooling2D(pool_size=(2, 2))(c2)

    # TASK 6A - BOTTLENECK: 32x32, 128 filters.
    b = Conv2D(128, 3, activation="relu", padding="same")(p2)
    b = Conv2D(128, 3, activation="relu", padding="same")(b)

    # TASK 6A - DECODER: upsample, concatenate skip, convolve.
    # Decoder block 1: 32x32 -> 64x64, 64 filters.
    u2 = UpSampling2D(size=(2, 2))(b)
    u2 = Concatenate()([u2, c2])
    c3 = Conv2D(64, 3, activation="relu", padding="same")(u2)
    c3 = Conv2D(64, 3, activation="relu", padding="same")(c3)

    # Decoder block 2: 64x64 -> 128x128, 32 filters.
    u1 = UpSampling2D(size=(2, 2))(c3)
    u1 = Concatenate()([u1, c1])
    c4 = Conv2D(32, 3, activation="relu", padding="same")(u1)
    c4 = Conv2D(32, 3, activation="relu", padding="same")(c4)

    # TASK 6A - OUTPUT: one probability per pixel for binary masks.
    activation = "sigmoid" if num_classes == 1 else "softmax"
    outputs = Conv2D(num_classes, 1, activation=activation,
                     name="segmentation_output")(c4)
    return Model(inputs=inputs, outputs=outputs, name="Simplified_UNet")


def main():
    print("========== TASK 6A: U-NET ARCHITECTURE ==========")
    print("TensorFlow version:", tf.__version__)
    model = build_unet(input_shape=(128, 128, 3), num_classes=1)
    model.summary()
    print("\nInput shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", f"{model.count_params():,}")
    assert model.output_shape == (None, 128, 128, 1)
    print("Output spatial dimensions match input: PASS")
    print("Final activation: sigmoid (binary segmentation)")
    print("\nTASK 6B: Written analysis is provided separately.")


if __name__ == "__main__":
    main()
