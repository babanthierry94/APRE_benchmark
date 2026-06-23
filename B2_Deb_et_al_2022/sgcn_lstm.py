import tensorflow as tf
from keras import layers, Model
import numpy as np 


class Graph:
    """Graph structure for skeleton-based action recognition."""
    
    def __init__(self, layout='kinectv2'):
        self.layout = layout

        self.AD1, self.AD2, self.bias_mat_1, self.bias_mat_2 = self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency matrices and bias matrices for GCN."""

        if self.layout == 'kinectv2':
            # Define skeleton connections (1-indexed, convert to 0-indexed)
            self.num_node = 25
            self.center = 21 - 1
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_1base = [
                (1, 2), (2, 21), (3, 21), (4, 3), (5, 21),
                (6, 5), (7, 6), (8, 7), (9, 21), (10, 9),
                (11, 10), (12, 11), (13, 1), (14, 13),
                (15, 14), (16, 15), (17, 1), (18, 17),
                (19, 18), (20, 19), (22, 23), (23, 8),
                (24, 25), (25, 12)
            ]
            neighbor_link = [(i - 1, j - 1) for (i, j) in neighbor_1base]
            edge = self_link + neighbor_link
        else:
            raise ValueError(f"Unknown layout: {self.layout}")
        
        # Build first-order adjacency matrix
        A1 = np.zeros((self.num_node, self.num_node), dtype=np.float32)
        for i, j in edge:
            A1[j, i] = 1
            A1[i, j] = 1
        
        # Build second-order adjacency matrix (neighbors of neighbors)
        A2 = np.linalg.matrix_power(A1, 2)
        A2 = np.clip(A2, 0, 1)  # Binary adjacency
        
        # Normalize adjacency matrices
        AD1 = self._normalize_adjacency(A1)
        AD2 = self._normalize_adjacency(A2)
        
        # Create bias matrices for attention mechanism
        bias_mat_1 = np.where(A1 != 0, AD1, -1e9).astype(np.float32)
        bias_mat_2 = np.where(A2 != 0, AD2, -1e9).astype(np.float32)
        
        # Convert to TensorFlow constants
        AD1 = tf.constant(AD1, dtype=tf.float32)
        AD2 = tf.constant(AD2, dtype=tf.float32)
        bias_mat_1 = tf.constant(bias_mat_1, dtype=tf.float32)
        bias_mat_2 = tf.constant(bias_mat_2, dtype=tf.float32)
        
        return AD1, AD2, bias_mat_1, bias_mat_2
    
    def _normalize_adjacency(self, adjacency):
        """Normalize adjacency matrix by row sum."""
        rowsum = np.array(adjacency.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.0
        r_mat_inv = np.diag(r_inv)
        normalized = r_mat_inv.dot(adjacency).astype(np.float32)
        return normalized
    
class SGCN_LSTM_Model():
    """Spatial-Temporal Graph Convolutional Network with LSTM for action recognition."""
    
    def __init__(self, layout='kinectv2', dropout_rate=0.25, timesteps=100, joints=25, in_channels=3, **kwargs):
        super().__init__(**kwargs)
        
        # Initialize graph structure
        graph = Graph(layout=layout)
        self.bias_mat_1 = graph.bias_mat_1
        self.bias_mat_2 = graph.bias_mat_2
        self.timesteps = timesteps
        self.joints = joints
        self.in_channels = in_channels
        self.dropout_rate = dropout_rate

    def _sgcn_block(self, x, i=0,dropout_rate=0.25):
        """Single SGCN block with spatial-temporal graph convolution."""
        # SGCN components
        temporal_conv = layers.Conv2D(64, (9, 1), padding="same", activation="relu", name="temporal_conv"+str(i))
        gcn_conv_1 = layers.Conv2D(64, (1, 1), activation="relu", name="gcn_conv_1"+str(i))
        gcn_conv_2 = layers.Conv2D(64, (1, 1), activation="relu", name="gcn_conv_2"+str(i))
        conv_lstm_1 = layers.ConvLSTM2D(25, (1, 1), return_sequences=True, name="conv_lstm_1"+str(i))
        conv_lstm_2 = layers.ConvLSTM2D(25, (1, 1), return_sequences=True, name="conv_lstm_2"+str(i))
        leaky_relu = layers.LeakyReLU()
        softmax = layers.Activation("softmax")
        
        # Multi-scale temporal convolutions
        z_conv1 = layers.Conv2D(16, (9, 1), padding="same", activation="relu", name="z_conv1"+str(i))
        z_conv2 = layers.Conv2D(16, (15, 1), padding="same", activation="relu", name="z_conv2"+str(i))
        z_conv3 = layers.Conv2D(16, (20, 1), padding="same", activation="relu", name="z_conv3"+str(i))
        self.concatenate = layers.Concatenate(axis=-1)

        # Dropout
        dropout1 = layers.Dropout(dropout_rate, name="dropout1_"+str(i))
        dropout2 = layers.Dropout(dropout_rate, name="dropout2_"+str(i))
        dropout3 = layers.Dropout(dropout_rate, name="dropout3_"+str(i))
        # Expand dimension before and squeeze after ConvLSTM
        expand1 = layers.Lambda(lambda x: tf.expand_dims(x, axis=-3))
        expand2 = layers.Lambda(lambda x: tf.expand_dims(x, axis=3))
        einsum1 = layers.Lambda(lambda x: tf.einsum('ntvw,ntwc->ntvc', x[0], x[1]))
        einsum2 = layers.Lambda(lambda x: tf.einsum('ntvw,ntwc->ntvc', x[0], x[1]))
        
        # Temporal convolution
        k1 = temporal_conv(x)
        k = self.concatenate([x, k1])
        # k1 (None, 100, 25, 67)

        # First-hop spatial GCN
        x1 = gcn_conv_1(k) # (None, 100, 25, 64)
        expand_x1 = expand1(x1) # (None, 100, 25, 1, 64)
        f_1 = conv_lstm_1(expand_x1) # (None, 100, 25, 1, 25)
        f_1 = f_1[:,:,:,0,:]
        
        # Attention coefficients with bias
        coefs_1 = softmax(leaky_relu(f_1) + self.bias_mat_1)
        gcn_x1 = einsum1([coefs_1, x1])
        
        # Second-hop spatial GCN
        y1 = gcn_conv_2(k)
        expand_y1 = expand2(y1)
        f_2 = conv_lstm_2(expand_y1)
        f_2 = f_2[:,:,:,0,:]

        # Attention coefficients with bias
        coefs_2 = softmax(leaky_relu(f_2) + self.bias_mat_2)
        # gcn_y1 = tf.einsum("ntvw,ntwc->ntvc", coefs_2, y1)
        gcn_y1 = einsum2([coefs_2, y1])
        
        # Concatenate multi-hop features
        gcn_out = self.concatenate([gcn_x1, gcn_y1])
        
        # Multi-scale temporal convolutions
        z1 = dropout1(z_conv1(gcn_out))
        z2 = dropout2(z_conv2(z1))
        z3 = dropout3(z_conv3(z2))
        
        return self.concatenate([z1, z2, z3])
    
    def _lstm_block(self, x, dropout_rate=0.25):
        """LSTM block for temporal modeling."""
        lstm1 = layers.LSTM(80, return_sequences=True, name="lstm1")
        lstm2 = layers.LSTM(40, return_sequences=True, name="lstm2")
        lstm3 = layers.LSTM(40, return_sequences=True, name="lstm3")
        lstm4 = layers.LSTM(80, name="lstm4")
        dropout1 = layers.Dropout(dropout_rate)
        dropout2 = layers.Dropout(dropout_rate)
        dropout3 = layers.Dropout(dropout_rate)
        dropout4 = layers.Dropout(dropout_rate)
        fc = layers.Dense(1, activation="linear", name="output")

        # Reshape: (batch, time, nodes, features) -> (batch, time, nodes*features)
        x = tf.keras.layers.Reshape(target_shape=(-1, x.shape[2]* x.shape[3]))(x)
        # Stacked LSTM layers with dropout
        x = lstm1(x)
        x = dropout1(x)
        x = lstm2(x)
        x = dropout2(x)
        x = lstm3(x)
        x = dropout3(x)
        x = lstm4(x)
        x = dropout4(x)
        out = fc(x)
        return out
    
    def create_model(self):
        seq_input = layers.Input(shape=(self.timesteps, self.joints, self.in_channels))
        x = self._sgcn_block(seq_input, i=1, dropout_rate=self.dropout_rate)
        y = self._sgcn_block(x, i=2, dropout_rate=self.dropout_rate)
        y = y + x
        z = self._sgcn_block(y, i=3, dropout_rate=self.dropout_rate)
        z = z + y        
        out = self._lstm_block(z, dropout_rate=self.dropout_rate)
        model = Model(seq_input, out)
        return model
