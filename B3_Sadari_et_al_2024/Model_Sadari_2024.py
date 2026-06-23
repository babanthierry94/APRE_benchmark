import numpy as np
import tensorflow as tf
from keras import layers, Model
from tcn import TCN
from scipy.ndimage import gaussian_filter1d

def createTCNLayers(input, dropout_rate=0.05):
    
    # print('shape of input:: ', input.shape)
    tcn_layer = TCN(
        # input_shape=(timesteps, n_dim),
        nb_filters=12,
        kernel_size=3,
        nb_stacks=1,
        dilations=(1, 2, 4, 8, 16, 32),
        padding='causal',
        use_skip_connections=True,
        dropout_rate=dropout_rate,
        return_sequences=True,
        activation='relu',
        kernel_initializer='he_normal',
        use_batch_norm=False,
        use_layer_norm=False,
        # use_weight_norm=False
    )(input)

    # print('shape of tcn_layer: ', tcn_layer.shape)
    return tcn_layer


def getTCNLayers(input_f, input_2, input_4, input_8):

    # print('--------------------------xxxx-----------------------------')
    tcn_1 = createTCNLayers(input_f, dropout_rate=0.07)

    tcn_2 = createTCNLayers(input_2, dropout_rate=0.07)
    #up_tcn_2 = layers.UpSampling1D(size = 2)(tcn_2)
    # print('tcn-2: ', tcn_2.shape)

    tcn_3 = createTCNLayers(input_4, dropout_rate=0.07)
    #up_tcn_3 = layers.UpSampling1D(size = 4)(tcn_3)
    # print('tcn-3: ', tcn_3.shape)

    tcn_5 = createTCNLayers(input_8, dropout_rate=0.07)
    #up_tcn_4 = layers.UpSampling1D(size = 8)(tcn_4)
    # print('tcn-5: ', tcn_5.shape)

    final_tcn = layers.Concatenate(axis=1)([tcn_1, tcn_2, tcn_3, tcn_5])
    # print('final_tcn: ', final_tcn.shape)
    # print('--------------------------xxxx-----------------------------')
    return final_tcn
     
def reorder_data_kinect_v2_your_grouping(x, nb_channels=4):

    # trunk : spineBase, spineMid, shoulderLeft, shoulderRight
    part1_spine_joints = [0, 1, 4, 8]
    # left arm : elbowLeft, wristLeft, handLeft, tipLeft
    part2_left_arm_joints = [5, 6, 7, 21]
    # right arm : elbowRight, wristRight, handRight, tipRight
    part3_right_arm_joints = [9, 10, 11, 23]
    # left leg : hipLeft, kneeLeft, ankleLeft, footLeft
    part4_left_leg_joints = [12, 13, 14, 15]
    # right leg : hipRight, kneeRight, ankleRight, footRight
    part5_right_leg_joints = [16, 17, 18, 19]

    # Helper function to get coordinate indices
    def get_coordinate_indices(joint_indices):
        """Convert joint indices to coordinate indices"""
        coord_indices = []
        for joint_idx in joint_indices:
            # Each joint has nb_channels coordinates: (x, y, z) or quaternion (x, y, z, w)
            for i in range(nb_channels):
                coord_indices.append(joint_idx * nb_channels + i)
        return coord_indices
    
    # Get coordinate indices for each part
    part1_coords = get_coordinate_indices(part1_spine_joints)  # 4 joints × num_channels = 12-16 features
    part2_coords = get_coordinate_indices(part2_left_arm_joints)
    part3_coords = get_coordinate_indices(part3_right_arm_joints)
    part4_coords = get_coordinate_indices(part4_left_leg_joints)
    part5_coords = get_coordinate_indices(part5_right_leg_joints)
    
    # Extract each body part
    part1_data = x[:, :, part1_coords]  # 12-16 features
    part2_data = x[:, :, part2_coords]
    part3_data = x[:, :, part3_coords]
    part4_data = x[:, :, part4_coords]
    part5_data = x[:, :, part5_coords]
    
    # Concatenate in the order: Trunk, Left Arm, Right Arm, Left Leg, Right Leg
    x_segmented = np.concatenate(
        [part1_data, part2_data, part3_data, part4_data, part5_data],
        axis=-1
    )

    # x_segmented = [part1_data, part2_data, part3_data, part4_data, part5_data]
    return x_segmented

def resample_for_pyramid_net(data_x):
    # data_x_2 = np.zeros((data_x.shape[0], int(data_x.shape[1]/2), data_x.shape[2]))
    # data_x_4 = np.zeros((data_x.shape[0], int(data_x.shape[1]/4), data_x.shape[2]))
    # data_x_8 = np.zeros((data_x.shape[0], int(data_x.shape[1]/8), data_x.shape[2]))
    data_x_2 = data_x[:,::2,:]
    data_x_4 = data_x[:,::4,:]
    data_x_8 = data_x[:,::8,:]
    return [data_x, data_x_2, data_x_4, data_x_8]

def filter_and_pad(data_X):
    # Filter the data using a Gaussian filter along the time axis (axis=1) for each channel
    smoothed_data = np.empty_like(data_X)
    for channel in range(data_X.shape[-1]):
        smoothed_data[:, :, channel] = gaussian_filter1d(data_X[:, :, channel], sigma=5)
    # The temporal pyramid requires that the length of the data sequences is divisible by 8.
    # The original length was 100 time steps, so we will repeat the first and last 2 data vectors to obtain sequences with 104 time steps
    final_data_X = np.concatenate((smoothed_data[:,:2,:], smoothed_data, smoothed_data[:,-2:,:]), axis = 1)
    return final_data_X

def create_LightPRA_model(train_x, valid_x, test_x):

    N, T, J, C = train_x.shape
    train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1) # (num_sequences, T, J*C)
    valid_x = valid_x.reshape(valid_x.shape[0], valid_x.shape[1], -1) if valid_x is not None else None
    test_x = test_x.reshape(test_x.shape[0], test_x.shape[1], -1) if test_x is not None else None

    pad_train_x = filter_and_pad(train_x)
    pad_valid_x = filter_and_pad(valid_x) if valid_x is not None else None
    pad_test_x = filter_and_pad(test_x) if test_x is not None else None

    timesteps = pad_train_x.shape[1]

    print('Shape of train_x after filtering and padding: ', pad_train_x.shape)

    input_train_x = resample_for_pyramid_net(reorder_data_kinect_v2_your_grouping(pad_train_x, nb_channels=C))
    input_valid_x = resample_for_pyramid_net(reorder_data_kinect_v2_your_grouping(pad_valid_x, nb_channels=C))
    input_test_x = resample_for_pyramid_net(reorder_data_kinect_v2_your_grouping(pad_test_x, nb_channels=C))
    

    # # n_dim = 80 # dimension after reordering the data into body parts
    # n_dim1 = 16 # trunk dimension
    # n_dim2 = 16 # left arm dimension
    # n_dim3 = 16 # right arm dimension
    # n_dim4 = 16 # left leg dimension
    # n_dim5 = 16 # right leg dimension

    n_dim = 5 * 4 * C  # 5 body parts, each with 4 joints, each joint with nb_channels features

    # Build the model ...
    #### Full scale sequences
    seq_input = layers.Input(shape = (timesteps, n_dim), name = 'full_scale')

    seq_input_trunk = layers.Lambda(lambda x: x[:, :, 0:16])(seq_input)
    seq_input_left_arm = layers.Lambda(lambda x: x[:, :, 16:32])(seq_input)
    seq_input_right_arm = layers.Lambda(lambda x: x[:, :, 32:48])(seq_input)
    seq_input_left_leg = layers.Lambda(lambda x: x[:, :, 48:64])(seq_input)
    seq_input_right_leg = layers.Lambda(lambda x: x[:, :, 64:80])(seq_input)

    #### Half scale sequences
    seq_input_2 = layers.Input(shape=(int(timesteps/2), n_dim), name='half_scale')

    seq_input_trunk_2 = layers.Lambda(lambda x: x[:, :, 0:16])(seq_input_2)
    seq_input_left_arm_2 = layers.Lambda(lambda x: x[:, :, 16:32])(seq_input_2)
    seq_input_right_arm_2 = layers.Lambda(lambda x: x[:, :, 32:48])(seq_input_2)
    seq_input_left_leg_2 = layers.Lambda(lambda x: x[:, :, 48:64])(seq_input_2)
    seq_input_right_leg_2 = layers.Lambda(lambda x: x[:, :, 64:80])(seq_input_2)

    #### Quarter scale sequences
    seq_input_4 = layers.Input(shape=(int(timesteps/4), n_dim), name='quarter_scale')

    seq_input_trunk_4 = layers.Lambda(lambda x: x[:, :, 0:16])(seq_input_4)
    seq_input_left_arm_4 = layers.Lambda(lambda x: x[:, :, 16:32])(seq_input_4)
    seq_input_right_arm_4 = layers.Lambda(lambda x: x[:, :, 32:48])(seq_input_4)
    seq_input_left_leg_4 = layers.Lambda(lambda x: x[:, :, 48:64])(seq_input_4)
    seq_input_right_leg_4 = layers.Lambda(lambda x: x[:, :, 64:80])(seq_input_4)

    #### Eighth scale sequences
    seq_input_8 = layers.Input(shape=(int(timesteps/8), n_dim), name='eighth_scale')

    seq_input_trunk_8 = layers.Lambda(lambda x: x[:, :, 0:16])(seq_input_8)
    seq_input_left_arm_8 = layers.Lambda(lambda x: x[:, :, 16:32])(seq_input_8)
    seq_input_right_arm_8 = layers.Lambda(lambda x: x[:, :, 32:48])(seq_input_8)
    seq_input_left_leg_8 = layers.Lambda(lambda x: x[:, :, 48:64])(seq_input_8)
    seq_input_right_leg_8 = layers.Lambda(lambda x: x[:, :, 64:80])(seq_input_8)

    concat_trunk = getTCNLayers(seq_input_trunk, seq_input_trunk_2, seq_input_trunk_4, seq_input_trunk_8)
    concat_left_arm = getTCNLayers(seq_input_left_arm, seq_input_left_arm_2, seq_input_left_arm_4, seq_input_left_arm_8)
    concat_right_arm = getTCNLayers(seq_input_right_arm, seq_input_right_arm_2, seq_input_right_arm_4, seq_input_right_arm_8)
    concat_left_leg = getTCNLayers(seq_input_left_leg, seq_input_left_leg_2, seq_input_left_leg_4, seq_input_left_leg_8)
    concat_right_leg = getTCNLayers(seq_input_right_leg, seq_input_right_leg_2, seq_input_right_leg_4, seq_input_right_leg_8)

    concat = layers.Concatenate(axis=-1)([concat_trunk, concat_left_arm, concat_right_arm, concat_left_leg, concat_right_leg])

    tcn_layer_final_1 = TCN(nb_filters=12,kernel_size=3,nb_stacks=1,dilations=(1, 2, 4, 8),
                            padding='same',use_skip_connections=True,dropout_rate=0.05, return_sequences=True,
                            activation='relu', kernel_initializer='he_normal', use_batch_norm=False, use_layer_norm=False,
                            )(concat)

    tcn_layer_final_2 = TCN(nb_filters=8,kernel_size=2,nb_stacks=1,dilations=(1, 2, 4),
                            padding='same',use_skip_connections=True,dropout_rate=0.05, return_sequences=True,
                            activation='relu', kernel_initializer='he_normal', use_batch_norm=True, use_layer_norm=False,
                            )(tcn_layer_final_1)

    tcn_layer_final_3 = TCN(nb_filters=6,kernel_size=3,nb_stacks=1,dilations=(1, 2),
                            padding='same',use_skip_connections=True,dropout_rate=0.05, return_sequences=False,
                            activation='relu', kernel_initializer='he_normal', use_batch_norm=False, use_layer_norm=False,
                            )(tcn_layer_final_2)

    # print('shape of tcn_layer_final: ', tcn_layer_final_3.shape)
    out = layers.Dense(1, activation = 'linear')(tcn_layer_final_3)

    # print('shape of out: ', out.shape)
    model = Model(inputs=[seq_input, seq_input_2, seq_input_4, seq_input_8], outputs=out, name="LightPRA")
    # model.summary()
    return model, input_train_x, input_valid_x, input_test_x