import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import math

# Helper for activation functions
def choose_activation(activation):
    if activation == 'relu':
        return layers.ReLU()
    elif activation == 'sigmoid':
        return layers.Activation('sigmoid')
    elif activation == 'tanh':
        return layers.Activation('tanh')
    elif activation == 'leaky_relu':
        return layers.LeakyReLU()
    elif activation == 'none':
        return None  # No activation function
    else:
        raise ValueError('Activation function not supported')

# GatingLayer: Applies gating mechanism based on global statistics
class GatingLayer(layers.Layer):
    def __init__(self, in_features, reduction_features=4, **kwargs):
        super(GatingLayer, self).__init__(**kwargs)
        self.in_features = in_features
        self.reduction_features = reduction_features
        self.fc = keras.Sequential([
            layers.Dense(reduction_features),  # Input: (N, 2*C), Output: (N, reduction_features)
            layers.ReLU(),
            layers.Dense(in_features),  # Output: (N, in_features)
            layers.Activation('sigmoid')  # Output: (N, in_features), values in [0,1]
        ])

    def call(self, x):  # Input x: (N, T, V, C) where N=batch, T=time, V=nodes, C=channels
        # Global average pooling along time and nodes (axis 1 and 2)
        mean = tf.reduce_mean(x, axis=[1, 2])  # Output: (N, C)
        # Global standard deviation pooling along time and nodes (axis 1 and 2)
        std = tf.math.reduce_std(x, axis=[1, 2])  # Output: (N, C)
        # Combine mean and std
        stats = tf.concat((mean, std), axis=1)  # Output: (N, 2*C)
        # Calculate gating weights via FC layer
        gate = self.fc(stats)  # Input: (N, 2*C), Output: (N, C)
        # Apply gating signal, adjust features for each channel
        # Reshape gate for element-wise multiplication: (batch_size, 1, 1, in_features)
        gated_x = x * tf.expand_dims(tf.expand_dims(gate, axis=1), axis=1)  # Output: (N, T, V, C)
        return gated_x, gate  # Return gated features and gate weights

# ChannelAttention: Computes attention weights for channels using average and max pooling
class ChannelAttention(layers.Layer):
    def __init__(self, num_features, reduction_ratio=16, **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.num_features = num_features
        # Global pooling operates on channels_last (N, H, W, C)
        self.avg_pool = layers.GlobalAveragePooling2D(keepdims=True)  # Output: (N, 1, 1, C)
        self.max_pool = layers.GlobalMaxPooling2D(keepdims=True)  # Output: (N, 1, 1, C)
        self.fc = keras.Sequential([
            layers.Conv2D(num_features // reduction_ratio, 1, use_bias=False, data_format='channels_last'),  # Input: (N,1,1,C), Output: (N,1,1,C//reduction_ratio)
            layers.ReLU(),
            layers.Conv2D(num_features, 1, use_bias=False, data_format='channels_last')  # Output: (N,1,1,C)
        ])
        self.sigmoid = layers.Activation('sigmoid')  # Output: (N,1,1,C), values in [0,1]

    def call(self, x):  # Input x: (N, T, V, C)
        avg_out = self.fc(self.avg_pool(x))  # Output: (N, 1, 1, C)
        max_out = self.fc(self.max_pool(x))  # Output: (N, 1, 1, C)
        out = avg_out + max_out  # Output: (N, 1, 1, C)

        scale = self.sigmoid(out)  # Output: (N, 1, 1, C)

        return x * scale  # Output: (N, T, V, C), channel-attended features # Apply channel attention to original (N, T, V, C)

# SpatialAttention: Computes attention weights for spatial locations
class SpatialAttention(layers.Layer):
    def __init__(self, kernel_size=5, **kwargs):
        super(SpatialAttention, self).__init__(**kwargs)
        self.conv1 = layers.Conv2D(1, kernel_size, padding='same', use_bias=False, data_format='channels_last')  # Input: (N,T,V,2), Output: (N,T,V,1)
        self.sigmoid = layers.Activation('sigmoid')  # Output: (N,T,V,1), values in [0,1]

    def call(self, x):  # Input x: (N, T, V, C)
        avg_out = tf.reduce_mean(x, axis=-1, keepdims=True)  # Output: (N, T, V, 1)
        max_out = tf.reduce_max(x, axis=-1, keepdims=True)   # Output: (N, T, V, 1)
        combined = tf.concat([avg_out, max_out], axis=-1)    # Output: (N, T, V, 2)
        out = self.conv1(combined)  # Output: (N, T, V, 1)

        scale = self.sigmoid(out)  # Output: (N, T, V, 1)

        return x * scale  # Output: (N, T, V, C), spatially attended features

# CBAM: Convolutional Block Attention Module combining channel and spatial attention
class CBAM(layers.Layer):
    def __init__(self, num_features, reduction_ratio=12, spatial_kernel_size=5, **kwargs):
        super(CBAM, self).__init__(**kwargs)
        self.ca = ChannelAttention(num_features, reduction_ratio)
        self.sa = SpatialAttention(spatial_kernel_size)

    def call(self, x):  # Input x: (N, T, V, C)
        x = x * self.ca(x)  # Apply channel attention, Output: (N, T, V, C)
        x = x * self.sa(x)  # Apply spatial attention, Output: (N, T, V, C)
        return x  # Output: (N, T, V, C), attended features

# RegressionHead: Fully connected layers for regression output
class RegressionHead(layers.Layer):
    def __init__(self, input_dim, **kwargs):
        super(RegressionHead, self).__init__(**kwargs)
        self.fc = keras.Sequential([
            layers.Dense(256),  # Input: (N, input_dim), Output: (N, 256)
            layers.BatchNormalization(axis=-1),  # Output: (N, 256)
            layers.LeakyReLU(),  # Output: (N, 256)
            layers.Dropout(0.1),  # Output: (N, 256)

            layers.Dense(128),  # Output: (N, 128)
            layers.BatchNormalization(axis=-1),  # Output: (N, 128)
            layers.LeakyReLU(),  # Output: (N, 128)
            layers.Dropout(0.1),  # Output: (N, 128)

            layers.Dense(64),  # Output: (N, 64)
            layers.BatchNormalization(axis=-1),  # Output: (N, 64)
            layers.LeakyReLU(),  # Output: (N, 64)
            layers.Dropout(0.05),  # Output: (N, 64)

            layers.Dense(1),  # Output: (N, 1)
        ])

    def call(self, x):  # Input x: (N, input_dim)
        return self.fc(x)  # Output: (N, 1), regression prediction

# Initialization functions for layers
def conv_init(layer):
    if isinstance(layer, layers.Conv2D):
        # Kaiming normal (He normal) is common for ReLU-like activations
        layer.kernel_initializer = keras.initializers.HeNormal()  # Initializes weights
        layer.bias_initializer = keras.initializers.Zeros()  # Initializes biases to zero

def bn_init(layer, scale):
    if isinstance(layer, layers.BatchNormalization):
        layer.gamma_initializer = keras.initializers.Constant(scale)  # Scale parameter
        layer.beta_initializer = keras.initializers.Zeros()  # Shift parameter

def conv_branch_init(layer, branches):
    if isinstance(layer, layers.Conv2D):
        # PyTorch equivalent is complex. Using HeNormal as a practical approximation.
        layer.kernel_initializer = keras.initializers.HeNormal()
        layer.bias_initializer = keras.initializers.Zeros()


class unit_tcn(layers.Layer):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, **kwargs):
        super(unit_tcn, self).__init__(**kwargs)
        pad = int((kernel_size - 1) / 2)
        # Input x is (N, T, V, C). Conv2D needs 'channels_last' data_format.
        self.pad_layer = layers.ZeroPadding2D(padding=((pad, pad), (0, 0)), data_format='channels_last')
        self.conv = layers.Conv2D(
            out_channels,
            kernel_size=(kernel_size, 1), # Kernel only acts on T dimension
            strides=(stride, 1),
            padding='valid', # Explicit padding handled by ZeroPadding2D
            data_format='channels_last'
        )
        self.bn = layers.BatchNormalization(axis=-1) # axis=-1 for channels_last
        self.relu = layers.ReLU()

        conv_init(self.conv)
        bn_init(self.bn, 1)

    def call(self, x, training=False):
        # x: (N, T, V, C)
        x = self.pad_layer(x)
        x = self.conv(x)
        x = self.bn(x, training=training)
        return self.relu(x)

class unit_gcn(layers.Layer):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4, num_subset=3, **kwargs):
        super(unit_gcn, self).__init__(**kwargs)
        inter_channels = out_channels // coff_embedding
        self.inter_c = inter_channels
        
        # A is a numpy array (3, V, V)
        self.A_tensor = tf.constant(A.astype(np.float32), dtype=tf.float32, name='A_fixed')
        # PA is a learnable parameter, initialized to zeros like A
        self.PA = tf.Variable(tf.zeros_like(self.A_tensor), dtype=tf.float32, name='PA_learnable')

        self.num_subset = num_subset

        # Conv2D layers with channels_last data_format
        self.conv_a = [layers.Conv2D(inter_channels, 1, data_format='channels_last') for _ in range(self.num_subset)]
        self.conv_b = [layers.Conv2D(inter_channels, 1, data_format='channels_last') for _ in range(self.num_subset)]
        self.conv_d = [layers.Conv2D(out_channels, 1, data_format='channels_last') for _ in range(self.num_subset)]

        if in_channels != out_channels:
            self.down = keras.Sequential([
                layers.Conv2D(out_channels, 1, data_format='channels_last'),
                layers.BatchNormalization(axis=-1)
            ])
        else:
            self.down = lambda x, training=False: x # Identity function

        self.bn = layers.BatchNormalization(axis=-1)
        self.relu = layers.ReLU()

        for conv_layer in self.conv_a + self.conv_b + self.conv_d:
            conv_init(conv_layer)
        bn_init(self.bn, 1e-6) # Specific init for the final BN in PyTorch
        if isinstance(self.down, keras.Sequential):
            bn_init(self.down.layers[1], 1) # For the BN in residual downsample path

        for i in range(self.num_subset):
            conv_branch_init(self.conv_d[i], self.num_subset)

    def call(self, x, training=False):
        # x: (N, T, V, C)
        N, T, V, C = tf.shape(x)
        
        A_combined = self.A_tensor + self.PA # (3, V, V) + (3, V, V) -> (3, V, V)

        y = None
        for i in range(self.num_subset):
            # PyTorch: A1 = self.conv_a[i](x).permute(0, 3, 1, 2).contiguous().view(N, V, self.inter_c * T)
            # TF channels_last: x is (N, T, V, C). conv_a[i](x) is (N, T, V, inter_c)
            # Reshape to (N, V, T * inter_c)
            A1_conv = self.conv_a[i](x) # (N, T, V, inter_c)
            A1 = tf.transpose(A1_conv, perm=[0, 2, 1, 3]) # (N, V, T, inter_c)
            A1 = tf.reshape(A1, (N, V, T * self.inter_c))

            # PyTorch: A2 = self.conv_b[i](x).view(N, self.inter_c * T, V)
            # TF channels_last: x is (N, T, V, C). conv_b[i](x) is (N, T, V, inter_c)
            # Reshape to (N, T * inter_c, V)
            A2_conv = self.conv_b[i](x) # (N, T, V, inter_c)
            A2 = tf.transpose(A2_conv, perm=[0, 1, 3, 2]) # (N, T, inter_c, V)
            A2 = tf.reshape(A2, (N, T * self.inter_c, V))

            attention_matrix = tf.matmul(A1, A2) / tf.cast(self.inter_c * T, tf.float32)
            A_attention = tf.nn.softmax(attention_matrix, axis=-1) # Softmax over last dimension (V)
            A_final = A_attention + tf.expand_dims(A_combined[i], axis=0) # (N, V, V) + (1, V, V) -> (N, V, V)

            # PyTorch: A2 = x.view(N, C * T, V)
            # TF channels_last: x is (N, T, V, C). Reshape to (N, T * C, V)
            x_reshaped_for_matmul = tf.transpose(x, perm=[0, 1, 3, 2]) # (N, T, C, V)
            x_reshaped_for_matmul = tf.reshape(x_reshaped_for_matmul, (N, T * C, V))

            # PyTorch: z = self.conv_d[i](torch.matmul(A2, A1).view(N, C, T, V))
            # TF channels_last: matmul result is (N, T * C, V)
            graph_features = tf.matmul(x_reshaped_for_matmul, A_final) # (N, T * C, V)
            
            # Reshape to (N, T, V, C) for conv_d
            graph_features_reshaped = tf.reshape(graph_features, (N, T, C, V))
            graph_features_reshaped = tf.transpose(graph_features_reshaped, perm=[0, 1, 3, 2]) # (N, T, V, C)

            z = self.conv_d[i](graph_features_reshaped) # (N, T, V, out_channels)

            if y is None:
                y = z
            else:
                y += z

        y = self.bn(y, training=training)
        y += self.down(x, training=training)
        return self.relu(y)

class TCN_GCN_unit(layers.Layer):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, cbam=False, **kwargs):
        super(TCN_GCN_unit, self).__init__(**kwargs)
        self.gcn1 = unit_gcn(in_channels, out_channels, A)
        self.tcn1 = unit_tcn(out_channels, out_channels, stride=stride)
        self.relu = layers.ReLU()
        self.usecbam = cbam
        if self.usecbam:
            self.cbam = CBAM(out_channels) # num_features for CBAM is out_channels of TCN_GCN_unit

        if not residual:
            self.residual = lambda x, training=False: 0 # Zero tensor for addition
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x, training=False: x # Identity
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride) # Projection

    def call(self, x, training=False):
        # x: (N, T, V, C)
        residual_x = self.residual(x, training=training)
        gcn_out = self.gcn1(x, training=training)
        tcn_out = self.tcn1(gcn_out, training=training)
        
        out = tcn_out + residual_x
        if self.usecbam:
            out = self.cbam(out)
        return self.relu(out)


class MutiScale_Model(keras.Model):
    def __init__(self, MutiScaleModel_parameters, num_point=25, num_person=1, graph=None, in_channels=3, **kwargs):
        super(MutiScale_Model, self).__init__(**kwargs)
        self.use_gating = MutiScaleModel_parameters.get('use_gating', False)
        if self.use_gating:
            # GatingLayer expects (batch_size, T, V, num_node_features)
            # num_node_features is 'in_channels' passed to this constructor (e.g., 7)
            self.gating = GatingLayer(in_channels)

        self.use_cbam = MutiScaleModel_parameters.get('use_cbam', False)

        A = graph # Adjacency matrix, NumPy array (3, V, V)

        # data_bn operates on (N, Features, T)
        self.data_bn_input_features = num_person * in_channels * num_point
        self.data_bn = layers.BatchNormalization(axis=1) # axis=1 for (N, Features, T)

        # Layers for branch 1 (C=3 features)
        self.l1_1 = TCN_GCN_unit(3, 64, A, residual=False)
        self.l1_2 = TCN_GCN_unit(64, 64, A)
        self.l1_3 = TCN_GCN_unit(64, 64, A, cbam=self.use_cbam)
        self.l1_4 = TCN_GCN_unit(64, 64, A)
        self.l1_5 = TCN_GCN_unit(64, 64, A, cbam=self.use_cbam)

        # Layers for branch 2 (C=4 features)
        # l2_1 takes 4 channels in, outputs 60 channels. Total 4+60=64 channels.
        self.l2_1 = TCN_GCN_unit(4, 60, A, residual=False)
        self.l2_2 = TCN_GCN_unit(64, 64, A)
        self.l2_3 = TCN_GCN_unit(64, 64, A, cbam=self.use_cbam)
        self.l2_4 = TCN_GCN_unit(64, 64, A)
        self.l2_5 = TCN_GCN_unit(64, 64, A, cbam=self.use_cbam)

        # Layers for branch 3 (C=7 features)
        # l3_1 takes 7 channels in, outputs 57 channels. Total 7+57=64 channels.
        self.l3_1 = TCN_GCN_unit(7, 57, A, residual=False)
        self.l3_2 = TCN_GCN_unit(64, 64, A)
        self.l3_3 = TCN_GCN_unit(64, 64, A, cbam=self.use_cbam)
        self.l3_4 = TCN_GCN_unit(64, 64, A)
        self.l3_5 = TCN_GCN_unit(64, 64, A, cbam=self.use_cbam)

        self.fc = layers.Dense(1) # Final regression head

    def call(self, x_raw_input, training=False):
        # x_raw_input: (batch_size, T, V, C) e.g., (4, 32, 25, 7) - channels_last input
        # Handle cases where Keras tracing might infer multiple inputs due to slicing
        if isinstance(x_raw_input, (list, tuple)):
            if len(x_raw_input) == 2:
                # Assuming the tuple contains the split inputs (N, T, V, 3) and (N, T, V, 4)
                # We concatenate them back to (N, T, V, 7)
                x = tf.concat(x_raw_input, axis=-1) # Concatenate along the channel dimension
            else:
                raise ValueError(f"Unexpected tuple input for MutiScale_Model.call: {x_raw_input}")
        else:
            x = x_raw_input
        
        gat = None

        # Get dynamic shapes of the now (N, T, V, C) tensor
        shape_x = tf.shape(x)
        N_orig = shape_x[0]
        T_orig = shape_x[1]
        V_orig = shape_x[2]
        C_input_orig = shape_x[3]
        M_inter = tf.constant(1, dtype=tf.int32) # num_person is 1

        # Reshape for BatchNorm1d (expected format: N, Features, Time)
        # Current x: (N, T, V, C). Flatten V and C into Features.
        x_for_bn = tf.reshape(x, (N_orig, T_orig, V_orig * C_input_orig))
        x_for_bn = tf.transpose(x_for_bn, perm=[0, 2, 1]) # (N, V*C, T)
        
        x_bn = self.data_bn(x_for_bn, training=training)

        # Reshape back to (N, T, V, C)
        x_unflattened = tf.transpose(x_bn, perm=[0, 2, 1]) # (N, T, V*C)
        x = tf.reshape(x_unflattened, (N_orig, T_orig, V_orig, C_input_orig)) # (N, T, V, C)

        # Now x is (N, T, V, C) as expected by TCN_GCN_unit and GatingLayer

        x1_input = x[:, :, :, :3]  # (N, T, V, C=3)
        x2_input = x[:, :, :, 3:7] # (N, T, V, C=4)
        x3_input = x               # (N, T, V, C=7)

        if self.use_gating:
            x3_input, gat = self.gating(x3_input) # x3_input is now correctly (N, T, V, C)

        # Branch 1
        x1 = self.l1_1(x1_input, training=training)
        x1 = self.l1_2(x1, training=training)
        x1 = self.l1_3(x1, training=training)
        x1 = self.l1_4(x1, training=training)
        x1 = self.l1_5(x1, training=training)
        
        # Global average pooling over T and V dimensions: (N, T, V, 64) -> (N, 64)
        x1_feature = tf.reduce_mean(x1, axis=[1, 2]) # (N, 64)

        # Branch 2
        l2_1_out = self.l2_1(x2_input, training=training) # (N, T, V, 60)
        x2_cat = tf.concat((x2_input, l2_1_out), axis=-1) # (N, T, V, 4+60) = (N, T, V, 64)
        
        # Element-wise average with branch 1's output
        x2 = (x1 + x2_cat) / 2.0 # (N, T, V, 64)

        x2 = self.l2_2(x2, training=training)
        x2 = self.l2_3(x2, training=training)
        x2 = self.l2_4(x2, training=training)
        x2 = self.l2_5(x2, training=training)
        
        x2_feature = tf.reduce_mean(x2, axis=[1, 2]) # (N, 64)

        # Branch 3
        l3_1_out = self.l3_1(x3_input, training=training) # (N, T, V, 57)
        x3_cat = tf.concat((x3_input, l3_1_out), axis=-1) # (N, T, V, 7+57) = (N, T, V, 64)
        
        # Element-wise average with previous branch outputs
        x3 = (x1 + x2 + x3_cat) / 3.0 # (N, T, V, 64)

        x3 = self.l3_2(x3, training=training)
        x3 = self.l3_3(x3, training=training)
        x3 = self.l3_4(x3, training=training)
        x3 = self.l3_5(x3, training=training)
        
        x3_feature = tf.reduce_mean(x3, axis=[1, 2]) # (N, 64)

        cls_1 = self.fc(x1_feature)
        cls_2 = self.fc(x2_feature)
        cls_3 = self.fc(x3_feature)

        # Xteacher, Yteacher, Xstudent = x1_feature, labels[:, 0], x3_feature
        return cls_1, cls_2, cls_3, gat, x1_feature, x3_feature


# Graph utility functions (NumPy based, compatible with TensorFlow)
num_node = 25
self_link = [(i, i) for i in range(num_node)]
inward_ori_index = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6),
                    (8, 7), (9, 21), (10, 9), (11, 10), (12, 11), (13, 1),
                    (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18),
                    (20, 19), (22, 23), (23, 8), (24, 25), (25, 12)]
inward = [(i - 1, j - 1) for (i, j) in inward_ori_index]
outward = [(j, i) for (i, j) in inward]
neighbor = inward + outward

def edge2mat(link, num_node):
    A = np.zeros((num_node, num_node))
    for i, j in link:
        A[j, i] = 1
    return A

def normalize_digraph(A):  # Divide by sum of each column
    Dl = np.sum(A, 0)
    h, w = A.shape
    Dn = np.zeros((w, w))
    for i in range(w):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    AD = np.dot(A, Dn)
    return AD

def get_spatial_graph(num_node, self_link, inward, outward):
    I = edge2mat(self_link, num_node)
    In = normalize_digraph(edge2mat(inward, num_node))
    Out = normalize_digraph(edge2mat(outward, num_node))
    A = np.stack((I, In, Out)) # (3, V, V)
    return A

class Graph:
    def __init__(self, labeling_mode='spatial'):
        self.A = self.get_adjacency_matrix(labeling_mode)
        self.num_node = num_node
        self.self_link = self_link
        self.inward = inward
        self.outward = outward
        self.neighbor = neighbor

    def get_adjacency_matrix(self, labeling_mode=None):
        if labeling_mode is None:
            return self.A
        if labeling_mode == 'spatial':
            A = get_spatial_graph(num_node, self_link, inward, outward)
        else:
            raise ValueError()
        return A

def build_network(in_channel, MutiScaleModel_parameters):
    # Build the adjacency matrix for spatial graph
    A = Graph('spatial').get_adjacency_matrix()  # Output: NumPy array (3, 25, 25), representing self, inward, outward connections
    # The A passed to MutiScale_Model is a NumPy array, which will be converted to tf.constant inside unit_gcn
    # in_channel here refers to the total number of features (e.g., 7) in the input tensor.
    # Returns: MutiScale_Model instance, a Keras model expecting input shape (N, T, V, in_channel)
    return MutiScale_Model(MutiScaleModel_parameters, num_point=25, num_person=1, graph=A, in_channels=in_channel)