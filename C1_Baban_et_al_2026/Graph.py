import tensorflow as tf
import numpy as np


class Graph:
    """
    Graph to model skeletons extracted by OpenPose / NTU datasets.

    Parameters
    ----------
    strategy : str
        'uniform', 'distance', or 'spatial'

    layout : str
        'openpose', 'ntu-rgb+d', or 'ntu_edge'

    max_hop : int
        Maximum hop distance

    dilation : int
        Hop dilation spacing

    Outputs
    -------
    self.hop_dis : tf.Tensor
        Shape (V, V)

    self.A : tf.Tensor
        Shape:
            uniform  -> (1, V, V)
            distance -> (K, V, V)
            spatial  -> (K, V, V)
    """

    # ==========================================================
    # Constructor
    # ==========================================================

    def __init__(self, layout='openpose', strategy='uniform', max_hop=1, dilation=1):

        self.max_hop = max_hop
        self.dilation = dilation

        self.get_edge(layout)

        # (V, V)
        self.hop_dis = self.get_hop_distance(max_hop)

        # (K, V, V)
        self.process_adjacency(strategy)

    def __str__(self):
        return str(self.A.numpy())

    # ==========================================================
    # Edge Definition
    # ==========================================================

    def get_edge(self, layout):

        if layout == 'openpose':
            self.num_node = 18

            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_link = [
                (4, 3), (3, 2), (7, 6), (6, 5),
                (13, 12), (12, 11), (10, 9), (9, 8),
                (11, 5), (8, 2), (5, 1), (2, 1),
                (0, 1), (15, 0), (14, 0),
                (17, 15), (16, 14)
            ]

            self.edge = self_link + neighbor_link
            self.center = 1

        elif layout == 'ntu-rgb+d':
            self.num_node = 25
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

            self.edge = self_link + neighbor_link
            self.center = 20

        elif layout == 'ntu_edge':
            self.num_node = 24
            self_link = [(i, i) for i in range(self.num_node)]

            neighbor_1base = [
                (1, 2), (3, 2), (4, 3), (5, 2), (6, 5),
                (7, 6), (8, 7), (9, 2), (10, 9),
                (11, 10), (12, 11), (13, 1), (14, 13),
                (15, 14), (16, 15), (17, 1), (18, 17),
                (19, 18), (20, 19), (21, 22), (22, 8),
                (23, 24), (24, 12)
            ]

            neighbor_link = [(i - 1, j - 1) for (i, j) in neighbor_1base]

            self.edge = self_link + neighbor_link
            self.center = 2

        else:
            raise ValueError("Do Not Exist This Layout.")

    # ==========================================================
    # Hop Distance
    # ==========================================================

    def get_hop_distance(self, max_hop):
        """
        Compute hop distance matrix in TensorFlow (manual matrix power)
        Returns:
            hop_dis: (V, V) tf.Tensor
        """
        V = self.num_node

        # Adjacency matrix
        A = tf.zeros((V, V), dtype=tf.float32)
        for i, j in self.edge:
            A = tf.tensor_scatter_nd_update(A, [[i, j]], [1.0])
            A = tf.tensor_scatter_nd_update(A, [[j, i]], [1.0])

        # Initialize hop distance
        hop_dis = tf.fill((V, V), float('inf'))

        # Compute powers of A: A^0, A^1, ..., A^max_hop
        transfer_mat = []
        A_power = tf.eye(V, dtype=tf.float32)  # A^0 = I
        transfer_mat.append(A_power)

        for d in range(1, max_hop + 1):
            A_power = tf.matmul(A_power, A)  # multiply by A each time
            transfer_mat.append(A_power)

        # Convert to boolean matrices: reachable or not
        arrive_mat = [tf.greater(mat, 0) for mat in transfer_mat]

        # Assign hop distances
        for d in reversed(range(max_hop + 1)):
            hop_dis = tf.where(
                arrive_mat[d],
                tf.fill((V, V), float(d)),
                hop_dis
            )

        return hop_dis

    # ==========================================================
    # Adjacency Construction
    # ==========================================================

    def process_adjacency(self, strategy):
        """
        Build adjacency tensor.

        Output:
            uniform  -> (1, V, V)
            distance -> (K, V, V)
            spatial  -> (K, V, V)
        """

        valid_hop = list(range(0, self.max_hop + 1, self.dilation))

        adjacency = tf.zeros((self.num_node, self.num_node), dtype=tf.float32)

        for hop in valid_hop:
            mask = tf.equal(self.hop_dis, float(hop))
            adjacency = tf.where(mask, tf.ones_like(adjacency), adjacency)

        normalize_adjacency = self.normalize_digraph(adjacency)

        # --------------------------------------------------
        # UNIFORM
        # --------------------------------------------------
        if strategy == 'uniform':

            self.A = tf.expand_dims(normalize_adjacency, axis=0)

        # --------------------------------------------------
        # DISTANCE
        # --------------------------------------------------
        elif strategy == 'distance':

            A = []
            for hop in valid_hop:
                mask = tf.equal(self.hop_dis, float(hop))
                A.append(tf.where(mask, normalize_adjacency, tf.zeros_like(normalize_adjacency)))

            self.A = tf.stack(A)

        # --------------------------------------------------
        # SPATIAL
        # --------------------------------------------------
        elif strategy == 'spatial':

            A = []

            for hop in valid_hop:

                a_root = tf.zeros_like(normalize_adjacency)
                a_close = tf.zeros_like(normalize_adjacency)
                a_further = tf.zeros_like(normalize_adjacency)

                for i in range(self.num_node):
                    for j in range(self.num_node):

                        if self.hop_dis[j, i] == hop:

                            if self.hop_dis[j, self.center] == self.hop_dis[i, self.center]:
                                a_root = tf.tensor_scatter_nd_update(a_root, [[j, i]], [normalize_adjacency[j, i]])

                            elif self.hop_dis[j, self.center] > self.hop_dis[i, self.center]:
                                a_close = tf.tensor_scatter_nd_update(a_close, [[j, i]], [normalize_adjacency[j, i]])

                            else:
                                a_further = tf.tensor_scatter_nd_update(a_further, [[j, i]], [normalize_adjacency[j, i]])

                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)

            self.A = tf.stack(A)

        else:
            raise ValueError("Do Not Exist This Strategy")

    # ==========================================================
    # Normalization
    # ==========================================================

    def normalize_digraph(self, A):
        """
        Directed normalization.

        Input:  (V, V)
        Output: (V, V)
        """

        Dl = tf.reduce_sum(A, axis=0)
        Dn = tf.linalg.diag(tf.where(Dl > 0, tf.pow(Dl, -1.0), tf.zeros_like(Dl)))
        output = tf.matmul(A, Dn)
        return output

    def normalize_undigraph(self, A):
        """
        Symmetric normalization.

        Input:  (V, V)
        Output: (V, V)
        """

        Dl = tf.reduce_sum(A, axis=0)
        Dn = tf.linalg.diag(tf.where(Dl > 0, tf.pow(Dl, -0.5), tf.zeros_like(Dl)))
        output = tf.matmul(tf.matmul(Dn, A), Dn)
        return output