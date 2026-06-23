from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_percentage_error
import tensorflow as tf
from keras import layers, Model


# ---------------------------
# TCN Layer
# ---------------------------
class TCN(layers.Layer):
    def __init__(self, out_channels, kernel_size, dilation_rate, dropout_rate, **kwargs):
        super().__init__(**kwargs)
        
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.dropout_rate = dropout_rate
        
        self.conv = None
        self.bn = None
        self.relu = None
        self.dropout = None
        
    def build(self, input_shape):
        self.conv = layers.Conv2D(
            filters=self.out_channels, 
            kernel_size=(1, self.kernel_size), 
            padding='same', 
            dilation_rate=(1, self.dilation_rate)
        )
        
        self.bn = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.dropout = layers.Dropout(self.dropout_rate)
        
        self.conv.build(input_shape)
        
        conv_output_shape = (input_shape[0], input_shape[1], input_shape[2], self.out_channels)
        self.bn.build(conv_output_shape)
        
        super().build(input_shape)
        
    def call(self, x, training=False):
        if self.conv is None:
            self.build(x.shape)
            
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = self.relu(x)
        x = self.dropout(x, training=training)
        
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'dilation_rate': self.dilation_rate,
            'dropout_rate': self.dropout_rate
        })
        return config


# ---------------------------
# Graph Convolution Layer
# ---------------------------
class ConvTemporalGraphical(layers.Layer):
    """Graph convolution with temporal convolution."""
    def __init__(self, out_channels, kernel_size,
                 t_kernel_size=1, t_stride=1, t_padding=0, t_dilation=1, bias=True, **kwargs):
        super().__init__(**kwargs)
        
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.t_kernel_size = t_kernel_size
        self.t_stride = t_stride
        self.t_padding = t_padding
        self.t_dilation = t_dilation
        self.bias = bias
        
        self.conv = None
        
    def build(self, input_shape):
        # input_shape est un tuple pour les deux entrées (x, A)
        x_shape, A_shape = input_shape
        
        self.conv = layers.Conv2D(
            filters=self.out_channels * self.kernel_size,
            kernel_size=(self.t_kernel_size, 1),
            strides=(self.t_stride, 1),
            padding='same' if self.t_padding else 'valid',
            dilation_rate=(self.t_dilation, 1),
            use_bias=self.bias,
            name='temporal_conv'
        )
        
        self.conv.build(x_shape)
        super().build(input_shape)
        
    def call(self, inputs):
        x, A = inputs  # x: (N, T, V, C)
        
        if self.conv is None:
            self.build([x.shape, A.shape])
        
        batch_size = tf.shape(x)[0]
        t_in = tf.shape(x)[1]
        v = tf.shape(x)[2]

        # Temporal convolution
        x = self.conv(x)  # (N, T_out, V, C_out * K)
        t_out = tf.shape(x)[1]

        # Reshape to separate kernel dimension
        x = tf.reshape(x, [batch_size, t_out, v, self.kernel_size, self.out_channels])
        x = tf.transpose(x, [0, 3, 4, 1, 2])  # (N, K, C_out, T_out, V)

        # Graph convolution - concatenate hops
        hop_outputs = []
        for k in range(self.kernel_size):
            # Extract features for hop k: (N, C_out, T_out, V)
            hop_x = x[:, k, :, :, :]  # (N, C_out, T_out, V)
            # Apply adjacency matrix for hop k: (V, V)
            hop_x = tf.einsum('nctv,vw->nctv', hop_x, A[k])  # (N, C_out, T_out, V)
            # Transpose back to (N, T_out, V, C_out)
            hop_x = tf.transpose(hop_x, [0, 2, 3, 1])  # (N, T_out, V, C_out)
            hop_outputs.append(hop_x)
        
        # Concatenate along channel dimension
        x = tf.concat(hop_outputs, axis=-1)  # (N, T_out, V, K*C_out)
        
        return x, A
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            't_kernel_size': self.t_kernel_size,
            't_stride': self.t_stride,
            't_padding': self.t_padding,
            't_dilation': self.t_dilation,
            'bias': self.bias
        })
        return config


# ---------------------------
# ST-GCN Block
# ---------------------------
class STGCNBlock(layers.Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0.0, residual=True, A=None, **kwargs):
        super().__init__(**kwargs)
        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dropout = dropout
        self.residual = residual
        self.A = self.A = tf.Variable(initial_value=A, trainable=True)  # Adjacency matrix
        
        self.gcn = None
        self.tcn = None
        self.residual_block = None
        self.relu = None
        
    def build(self, input_shape):
        x_shape = input_shape
        A_shape = self.A.shape
        
        self.gcn = ConvTemporalGraphical(self.out_channels, self.kernel_size[1], t_kernel_size=1)
        self.gcn.build([x_shape, A_shape])
        
        # After GCN, channels become out_channels * kernel_size[1] (due to concatenation)
        gcn_output_channels = self.out_channels * self.kernel_size[1]
        
        self.tcn = tf.keras.Sequential([
            layers.BatchNormalization(name='tcn_bn1'),
            layers.ReLU(name='tcn_relu'),
            layers.Conv2D(
                gcn_output_channels, 
                kernel_size=(self.kernel_size[0], 1),
                strides=(self.stride, 1), 
                padding='same', 
                use_bias=False, 
                name='tcn_conv'
            ),
            layers.BatchNormalization(name='tcn_bn2'),
            layers.Dropout(self.dropout, name='tcn_dropout')
        ], name='tcn_block')
        
        # Build tcn
        gcn_output_shape = (x_shape[0], x_shape[1], x_shape[2], gcn_output_channels)
        self.tcn.build(gcn_output_shape)
        
        # Residual
        if not self.residual:
            self.residual_block = lambda x: 0
        elif (self.in_channels == gcn_output_channels) and (self.stride == 1):
            self.residual_block = lambda x: x
        else:
            self.residual_block = tf.keras.Sequential([
                layers.Conv2D(
                    gcn_output_channels, 
                    kernel_size=1, 
                    strides=(self.stride, 1), 
                    padding='valid', 
                    use_bias=False, 
                    name='residual_conv'
                ),
                layers.BatchNormalization(name='residual_bn')
            ], name='residual_block')
            self.residual_block.build(x_shape)
            
        self.relu = layers.ReLU(name='final_relu')
        
        super().build(input_shape)
        
    def call(self, x):
        A = self.A
        
        res = self.residual_block(x) if callable(self.residual_block) else self.residual_block
        
        x, A = self.gcn([x, A])
        x = self.tcn(x)
        
        # Ensure residual has same shape as x
        if isinstance(res, tf.Tensor) and res.shape[-1] != x.shape[-1]:
            # Project residual if needed
            res = layers.Conv2D(x.shape[-1], kernel_size=1, padding='same')(res)
        
        x = x + res
        x = self.relu(x)
        
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'stride': self.stride,
            'dropout': self.dropout,
            'residual': self.residual,
            'A': self.A.numpy().tolist() if self.A is not None else None
        })
        return config
    

# ----------------------------
# Pos and Ori fusion Block
# ----------------------------
class PosOriFusion(layers.Layer):
    def __init__(self, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        
    def build(self, input_shape):
        # Handle tuple of (pos_shape, ori_shape) or single shape
        if isinstance(input_shape, (list, tuple)) and len(input_shape) == 2:
            shape_pos, shape_ori = input_shape
        else:
            shape_pos, shape_ori = input_shape, None
            
        # Get channels (handle None shapes)
        C_pos = shape_pos[-1] if shape_pos is not None else 0
        C_ori = shape_ori[-1] if shape_ori is not None else 0
        self.C_total = C_pos + C_ori
        
        # Only create SE if both exist (otherwise it's just passthrough)
        if C_pos > 0 and C_ori > 0:
            reduced_dim = max(1, self.C_total // self.reduction)
            self.global_pool = layers.GlobalAveragePooling2D()
            self.fc1 = layers.Dense(reduced_dim, activation='relu', use_bias=False)
            self.fc2 = layers.Dense(self.C_total, activation='sigmoid', use_bias=False)
            self.use_se = True
        else:
            self.use_se = False
            
        super().build(input_shape)
    
    def call(self, pos, ori):
        # Combine inputs
        if pos is not None and ori is not None:
            combined = tf.concat([pos, ori], axis=-1)
        elif pos is not None:
            combined = pos
        elif ori is not None:
            combined = ori
        else:
            raise ValueError("At least one input required")
        
        # Apply SE only if both modalities exist
        if self.use_se:
            se = self.global_pool(combined)
            se = self.fc1(se)
            se = self.fc2(se)
            se = tf.reshape(se, (-1, 1, 1, self.C_total))
            return combined * se
        
        return combined
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'reduction': self.reduction
        })
        return config

# -----------------------------
# Spatio-Temporal attention module
# -----------------------------
class SpatioTemporalAttention(layers.Layer):
    def __init__(self, use_sigmoid=True, **kwargs):
        super().__init__(**kwargs)
        self.use_sigmoid = use_sigmoid
        
        self.attention_conv = None
        
    def build(self, input_shape):
        # input_shape: (B, T, V, C)
        
        self.attention_conv = layers.Conv2D(
            filters=1, 
            kernel_size=(1, 1), 
            padding='same', 
            use_bias=True
        )
        self.attention_conv.build(input_shape)
        super().build(input_shape)
        
    def call(self, x):
        # x: (B, T, V, C)
        
        if self.attention_conv is None:
            self.build(x.shape)
        
        logits = self.attention_conv(x)  # (B, T, V, 1)

        if self.use_sigmoid:
            alpha = tf.nn.sigmoid(logits)
        else:
            # Softmax over T*V
            B = tf.shape(logits)[0]
            T = tf.shape(logits)[1]
            V = tf.shape(logits)[2]

            logits_flat = tf.reshape(logits, (B, T * V))
            alpha = tf.nn.softmax(logits_flat, axis=-1)
            alpha = tf.reshape(alpha, (B, T, V, 1))

        # Residual attention
        out = x + x * alpha
        return out
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'use_sigmoid': self.use_sigmoid
        })
        return config


# ---------------------------
# ST-GCN Regression Model
# ---------------------------

class STGCN_model():
    def __init__(self, graph_A, timesteps=100, joints=25, in_channels=[3, 4], dropout=0.1, fusion_mode='ori', **kwargs):
        super().__init__(**kwargs)

        valid_fusion_modes = {'pos', 'ori', 'both'}
        if fusion_mode not in valid_fusion_modes:
            raise ValueError(f"fusion_mode must be one of {valid_fusion_modes}, got '{fusion_mode}'")

        self.A = tf.convert_to_tensor(graph_A, dtype=tf.float32)
        self.in_channels = in_channels
        self.dropout = dropout
        self.timesteps = timesteps
        self.joints = joints
        self.num_hops = self.A.shape[0]
        self.fusion_mode = fusion_mode

    def create_model(self):
        # Build the functional model
        self.input_layer = layers.Input(shape=(self.timesteps, self.joints, sum(self.in_channels)))
        x = self.input_layer

        # Split position and orientation streams
        x_pos = layers.Lambda(lambda x: x[:, :, :, :3])(x)
        x_ori = layers.Lambda(lambda x: x[:, :, :, 3:])(x)

        # Build position branch only when needed
        if self.fusion_mode in ('pos', 'both'):
            self.block1_pos = STGCNBlock(self.in_channels[0], 32, kernel_size=(9, self.num_hops), dropout=self.dropout, A=self.A)
            self.block2_pos = STGCNBlock(32 * self.num_hops, 64, kernel_size=(9, self.num_hops), dropout=self.dropout, A=self.A)
            self.block3_pos = STGCNBlock(64 * self.num_hops, 128, kernel_size=(9, self.num_hops), dropout=self.dropout, A=self.A)

            x_pos = self.block1_pos(x_pos)
            x_pos = self.block2_pos(x_pos)
            x_pos = self.block3_pos(x_pos)

        # Build orientation branch only when needed
        if self.fusion_mode in ('ori', 'both'):
            self.block1_ori = STGCNBlock(self.in_channels[1], 32, kernel_size=(9, self.num_hops), dropout=self.dropout, A=self.A)
            self.block2_ori = STGCNBlock(32 * self.num_hops, 64, kernel_size=(9, self.num_hops), dropout=self.dropout, A=self.A)
            self.block3_ori = STGCNBlock(64 * self.num_hops, 128, kernel_size=(9, self.num_hops), dropout=self.dropout, A=self.A)

            x_ori = self.block1_ori(x_ori)
            x_ori = self.block2_ori(x_ori)
            x_ori = self.block3_ori(x_ori)

        self.fusion = PosOriFusion(reduction=16)
        self.TCN_block1 = TCN(64, kernel_size=9, dilation_rate=1, dropout_rate=self.dropout)
        self.TCN_block2 = TCN(128, kernel_size=9, dilation_rate=2, dropout_rate=self.dropout)
        self.TCN_block3 = TCN(256, kernel_size=9, dilation_rate=4, dropout_rate=self.dropout)
        self.res_proj1 = layers.Conv2D(64, kernel_size=1, padding='same')
        self.res_proj2 = layers.Conv2D(128, kernel_size=1, padding='same')
        self.res_proj3 = layers.Conv2D(256, kernel_size=1, padding='same')

        self.attention = SpatioTemporalAttention(use_sigmoid=False)

        self.global_pool = layers.GlobalAveragePooling2D()
        self.fc_out = layers.Dense(1, activation='linear')

        # Explicit fusion behavior without None placeholders
        if self.fusion_mode == 'both':
            x_fused = self.fusion(x_pos, x_ori)
        elif self.fusion_mode == 'pos':
            x_fused = self.fusion(x_pos, None)
        else:
            x_fused = self.fusion(None, x_ori)

        # TCN Block 1 with residual
        res1 = self.res_proj1(x_fused)
        x = self.TCN_block1(x_fused)
        x = layers.Add()([x, res1])

        # TCN Block 2 with residual
        res2 = self.res_proj2(x)
        x = self.TCN_block2(x)
        x = layers.Add()([x, res2])

        # TCN Block 3 with residual
        res3 = self.res_proj3(x)
        x = self.TCN_block3(x)
        x = layers.Add()([x, res3])

        # Spatio-temporal attention
        x = self.attention(x)

        x = self.global_pool(x)
        x = self.fc_out(x)

        return Model(inputs=self.input_layer, outputs=x)