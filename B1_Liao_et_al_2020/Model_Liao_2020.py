import numpy as np
import tensorflow as tf
from keras.layers import (
    Input, Lambda, Conv1D, Dropout,
    concatenate, UpSampling1D, LSTM, Dense
)
from keras.models import Model


# ============================================================================
# 1. DATA PREPARATION
# ============================================================================

def reorder_data_kinect_v2_your_grouping(x, nb_channels=4):
    """Reorder skeleton joints into body-part groups."""

    # TRUNK (SpineBase, SpineMid, Neck, Head) - 0-based indices: 0, 1, 2, 3
    # LEFT ARM (ShoulderLeft, ElbowLeft, WristLeft, HandLeft) - 0-based indices: 4, 5, 6, 7
    # RIGHT ARM (ShoulderRight, ElbowRight, WristRight, HandRight) - 0-based indices: 8, 9, 10, 11
    # LEFT LEG (HipLeft, KneeLeft, AnkleLeft, FootLeft) - 0-based indices: 12, 13, 14, 15
    # RIGHT LEG (HipRight, KneeRight, AnkleRight, FootRight) - 0-based indices: 16, 17, 18, 19
    # Missing joints : SpineShoulder, HandTipLeft, ThumbLeft, HandTipRight, ThumbRight - 0-based indices: 20, 21, 22, 23, 24

    body_parts = {
        "trunk":       [0, 1, 2, 3],
        "left_arm":    [4, 5, 6, 7],
        "right_arm":   [8, 9, 10, 11],
        "left_leg":    [12, 13, 14, 15],
        "right_leg":   [16, 17, 18, 19],
    }

    def get_coordinate_indices(joint_indices):
        return [
            joint_idx * nb_channels + i
            for joint_idx in joint_indices
            for i in range(nb_channels)
        ]

    part_coords = {
        name: get_coordinate_indices(indices)
        for name, indices in body_parts.items()
    }

    part_data = {
        name: x[:, :, coords]
        for name, coords in part_coords.items()
    }

    # Concatenation order: [trunk, right arm, left arm, right leg, left leg]
    x_segmented = np.concatenate(
        [
            part_data["trunk"],
            part_data["right_arm"],
            part_data["left_arm"],
            part_data["right_leg"],
            part_data["left_leg"],
        ],
        axis=-1,
    )

    return x_segmented


def prepare_temporal_pyramid_data(X_train, X_val, X_test=None, target_divisible_by=8):
    """Pad sequences and create multi-scale temporal versions."""

    current_length = X_train.shape[1]
    padding_needed = (target_divisible_by - current_length % target_divisible_by) % target_divisible_by

    if padding_needed > 0:
        pad_before = padding_needed // 2
        pad_after = padding_needed - pad_before

        def pad_data(X):
            return np.concatenate(
                (X[:, :pad_before], X, X[:, -pad_after:]),
                axis=1
            )

        X_train = pad_data(X_train)
        if X_val is not None:
            X_val = pad_data(X_val)
        if X_test is not None:
            X_test = pad_data(X_test)

    # print(f"Training sequences dimension: {X_train.shape}")
    # if X_val is not None:
    #     print(f"Validation sequences dimension: {X_val.shape}")
    # if X_test is not None:
    #     print(f"Test sequences dimension: {X_test.shape}")

    def reshape_data(X):
        return X.reshape(X.shape[0], X.shape[1], -1)

    train_x = reshape_data(X_train)
    valid_x = reshape_data(X_val) if X_val is not None else None
    test_x = reshape_data(X_test) if X_test is not None else None

    def downsample(X, factor):
        return X[:, ::factor, :]

    data = {
        "train": {
            "original": train_x,
            "downsampled_2": downsample(train_x, 2),
            "downsampled_4": downsample(train_x, 4),
            "downsampled_8": downsample(train_x, 8),
        },
        "val": None,
        "test": None,
        "new_length": train_x.shape[1],
    }

    if valid_x is not None:
        data["val"] = {
            "original": valid_x,
            "downsampled_2": downsample(valid_x, 2),
            "downsampled_4": downsample(valid_x, 4),
            "downsampled_8": downsample(valid_x, 8),
        }

    if test_x is not None:
        data["test"] = {
            "original": test_x,
            "downsampled_2": downsample(test_x, 2),
            "downsampled_4": downsample(test_x, 4),
            "downsampled_8": downsample(test_x, 8),
        }

    return data


# ============================================================================
# 2. MODEL ARCHITECTURE
# ============================================================================

def MultiBranchConv1D(input_tensor, filters1, kernel_size1, strides1, strides2):
    """Inception-style multi-branch Conv1D block."""

    def conv_block(x, k, s):
        x = Conv1D(filters1, k, strides=s, padding="same", activation="relu")(x)
        return Dropout(0.25)(x)

    x1 = conv_block(input_tensor, kernel_size1 + 2, strides1)
    x2 = conv_block(input_tensor, kernel_size1 + 6, strides1)
    x3 = conv_block(input_tensor, kernel_size1 + 12, strides1)

    y = concatenate([x1, x2, x3], axis=-1)

    x4 = conv_block(y, kernel_size1, strides2)
    x5 = conv_block(y, kernel_size1 + 2, strides2)
    x6 = conv_block(y, kernel_size1 + 4, strides2)

    return concatenate([x4, x5, x6], axis=-1)


def TempPyramid(input_f, input_2, input_4, input_8, seq_len, n_dims):
    """Temporal pyramid multi-scale processing."""

    conv1 = MultiBranchConv1D(input_f, 64, 3, 2, 2)
    conv2 = MultiBranchConv1D(input_2, 64, 3, 2, 1)
    conv3 = MultiBranchConv1D(input_4, 64, 3, 1, 1)
    conv4 = MultiBranchConv1D(input_8, 64, 3, 1, 1)

    upsampled = UpSampling1D(size=2)(conv4)

    return concatenate([conv1, conv2, conv3, upsampled], axis=-1)


def build_temporal_pyramid_model(seq_len=104, n_dim=60, n_dim1=12):
    """Build full Temporal Pyramid model."""

    def slice_part(x, start, end):
        return Lambda(lambda t: t[:, :, start:end])(x)

    # Inputs
    seq_input = Input(shape=(seq_len, n_dim), name="full_scale")
    seq_input_2 = Input(shape=(seq_len // 2, n_dim), name="half_scale")
    seq_input_4 = Input(shape=(seq_len // 4, n_dim), name="quarter_scale")
    seq_input_8 = Input(shape=(seq_len // 8, n_dim), name="eighth_scale")

    def split_parts(x):
        return [slice_part(x, i, i + 12) for i in range(0, 60, 12)]

    parts_full = split_parts(seq_input)
    parts_2 = split_parts(seq_input_2)
    parts_4 = split_parts(seq_input_4)
    parts_8 = split_parts(seq_input_8)

    pyramid_outputs = [
        TempPyramid(pf, p2, p4, p8, seq_len, n_dim1)
        for pf, p2, p4, p8 in zip(parts_full, parts_2, parts_4, parts_8)
    ]

    concat = concatenate(pyramid_outputs, axis=-1)

    rec = LSTM(80, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(concat)
    rec = LSTM(40, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(rec)
    rec = LSTM(40, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(rec)
    rec = LSTM(80, dropout=0.2, recurrent_dropout=0.2)(rec)

    # rec = LSTM(80, return_sequences=True)(concat)
    # rec = LSTM(40, return_sequences=True)(rec)
    # rec = LSTM(40, return_sequences=True)(rec)
    # rec = LSTM(80)(rec)

    out = Dense(1, activation="linear", name="output")(rec)

    return Model(
        inputs=[seq_input, seq_input_2, seq_input_4, seq_input_8],
        outputs=out,
    )


# ============================================================================
# 3. PIPELINE WRAPPER
# ============================================================================


def prepare_data_and_build_model(X_train, X_val=None, X_test=None, nb_channels=4):

    prepared_data = prepare_temporal_pyramid_data(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        target_divisible_by=8,
    )

    train = prepared_data["train"]
    val = prepared_data["val"]
    test = prepared_data["test"]
    seq_len = prepared_data["new_length"]

    # print(f"New sequence length: {seq_len}")

    def reorder_set(data):
        return [
            reorder_data_kinect_v2_your_grouping(data["original"], nb_channels),
            reorder_data_kinect_v2_your_grouping(data["downsampled_2"], nb_channels),
            reorder_data_kinect_v2_your_grouping(data["downsampled_4"], nb_channels),
            reorder_data_kinect_v2_your_grouping(data["downsampled_8"], nb_channels),
        ]

    input_train = reorder_set(train)
    input_val = reorder_set(val) if val else None
    input_test = reorder_set(test) if test else None

    # print("Training data shape after reordering:")
    # print(f"  Full scale: {input_train[0].shape}")
    # print(f"  Half scale: {input_train[1].shape}")
    # print(f"  Quarter scale: {input_train[2].shape}")
    # print(f"  Eighth scale: {input_train[3].shape}")

    n_dim = 5 * 4 * nb_channels
    n_dim1 = 4 * nb_channels

    model = build_temporal_pyramid_model(
        seq_len=seq_len,
        n_dim=n_dim,
        n_dim1=n_dim1,
    )

    return model, input_train, input_val, input_test