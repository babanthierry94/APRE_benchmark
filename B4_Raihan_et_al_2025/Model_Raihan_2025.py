import tensorflow as tf
from keras import layers, Model

# Kinect v2 JointType indices (0-24)
# 0:  SpineBase
# 1:  SpineMid
# 2:  Neck
# 3:  Head           ❌ Null orientation
# 4:  ShoulderLeft
# 5:  ElbowLeft
# 6:  WristLeft
# 7:  HandLeft
# 8:  ShoulderRight
# 9:  ElbowRight
# 10: WristRight
# 11: HandRight
# 12: HipLeft
# 13: KneeLeft
# 14: AnkleLeft
# 15: FootLeft       ❌ Null orientation
# 16: HipRight
# 17: KneeRight
# 18: AnkleRight
# 19: FootRight      ❌ Null orientation
# 20: SpineShoulder
# 21: HandTipLeft    ❌ Null orientation
# 22: ThumbLeft      ❌ Null orientation
# 23: HandTipRight   ❌ Null orientation
# 24: ThumbRight     ❌ Null orientation

# The 7 null joints (indices with no valid orientation)
null_joints = [3, 15, 19, 21, 22, 23, 24]  # Head, FootLeft, FootRight, HandTips, Thumbs

def get_non_null_JO(data_JO):
    # data_JO = data[:, :, :, 3:]  # shape: (N, T, 25, 4)
    # Define non-null joints (18 joints)
    non_null_joints = [
        0, 1, 2,     # SpineBase, SpineMid, Neck
        4, 5, 6, 7,  # Left arm: Shoulder, Elbow, Wrist, Hand
        8, 9, 10, 11, # Right arm: Shoulder, Elbow, Wrist, Hand
        12, 13, 14,   # Left leg: Hip, Knee, Ankle
        16, 17, 18,   # Right leg: Hip, Knee, Ankle
        20            # SpineShoulder
    ]

    data_JO_non_null = data_JO[:, :, non_null_joints, :]  # shape: (N, T, 18, 4)
    return data_JO_non_null

def se_block(input_tensor, ratio=16):
    # Get the number of channels
    channels = input_tensor.shape[-1]
    se = layers.GlobalAveragePooling1D()(input_tensor)
    se = layers.Dense(
        units=max(1, channels // ratio),  # Ensure at least 1 neuron
        activation='relu'
    )(se)
    se = layers.Dense(
        units=channels,
        activation='sigmoid'  # σ is sigmoid
    )(se)
    
    # Reshape to match the input dimensions for multiplication
    se = layers.Reshape((1, channels))(se)
    output_tensor = layers.multiply([input_tensor, se])
    
    return output_tensor

def CNN_SE(input_shape, filters=(56, 24, 57), kernel_sizes=(3, 3, 2), ratio=(16, 16)):

    inputs = layers.Input(shape=input_shape)  # (N, 100, 18, 4)
    x = layers.Reshape((input_shape[0], input_shape[1] * input_shape[2]))(inputs)
    # Now x shape: (None, 100, 72)
    # Block 1
    x = layers.Conv1D(filters=filters[0], kernel_size=kernel_sizes[0], padding='same')(x)
    x = layers.ReLU()(x)
    x = se_block(x, ratio=ratio[0])
    # Block 2
    x = layers.Conv1D(filters=filters[1], kernel_size=kernel_sizes[1], padding='same')(x)
    x = layers.ReLU()(x)
    x = se_block(x, ratio=ratio[1])
    # Block 3
    x = layers.Conv1D(filters=filters[2], kernel_size=kernel_sizes[2], padding='same')(x)
    x = layers.ReLU()(x)
    # Final Block
    x = layers.Flatten()(x)
    # In the paper there use Sigmoid activation function
    score = layers.Dense(1, activation='sigmoid', name='score')(x)
    model = Model(inputs=inputs, outputs=score)

    return model

def create_raihan_model(X_train, X_val, X_test, filters_size=(56, 24, 57), kernel_sizes=(3, 3, 2), ratio=(5, 6)):

    input_train_x = get_non_null_JO(X_train)
    input_valid_x = get_non_null_JO(X_val)
    input_test_x = get_non_null_JO(X_test)

    input_shape = input_train_x.shape[1:]  # (T, V, C) = (100, 18, 4)
    print(f"Input shape for CNN_SE: {input_shape}")
    model = CNN_SE(input_shape=input_shape, filters=filters_size, kernel_sizes=kernel_sizes, ratio=ratio)

    return model, input_train_x, input_valid_x, input_test_x
