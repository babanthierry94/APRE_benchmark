import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from Data_Processing import Data_Loader

def build_dataset(filename, batch_size=32):
    """
    Build TensorFlow dataset pipelines from the data loader
    
    Args:
        filename: Path to data file/folder
        batch_size: Batch size for training
    
    Returns:
        train_dataset, val_dataset, test_dataset: tf.data.Dataset objects
        data_loader: The Data_Loader instance
    """
    
    # Load data using Data_Loader
    data_loader = Data_Loader(filename)  # Loads and preprocesses data, scaled_x1: (N, T, V, C1), scaled_x2: (N, T, V, C2), scaled_y: (N, 1)
    dataseed = random.randint(0, 10000)
    print(f"Random seed: {dataseed}")
    
    # First split: train+val vs test (80% train+val, 20% test)
    train_x1, test_x1, train_x2, test_x2, train_y, test_y = train_test_split(
        data_loader.scaled_x1,  # Shape: (N*0.8, T, V, C1)
        data_loader.scaled_x2,  # Shape: (N*0.8, T, V, C2)
        data_loader.scaled_y,   # Shape: (N*0.8, 1)
        test_size=0.2, 
        random_state=dataseed,
        shuffle=True,
        stratify=data_loader.scaled_y
    )
    
    # Second split: train vs val (84.5% train, 15.5% val of the 80% = ~67.6% train, 12.4% val total)
    train_x1, val_x1, train_x2, val_x2, train_y, val_y = train_test_split(
        train_x1,  # Shape: (N*0.8*0.845, T, V, C1)
        train_x2,  # Shape: (N*0.8*0.845, T, V, C2)
        train_y,   # Shape: (N*0.8*0.845, 1)
        test_size=0.155, 
        random_state=dataseed,
        shuffle=True,
        stratify=train_y
    )
    
    # Convert to TensorFlow tensors
    train_x1 = tf.convert_to_tensor(train_x1, dtype=tf.float32)  # Shape: (train_N, T, V, C1)
    val_x1 = tf.convert_to_tensor(val_x1, dtype=tf.float32)      # Shape: (val_N, T, V, C1)
    test_x1 = tf.convert_to_tensor(test_x1, dtype=tf.float32)    # Shape: (test_N, T, V, C1)
    
    train_x2 = tf.convert_to_tensor(train_x2, dtype=tf.float32)  # Shape: (train_N, T, V, C2)
    val_x2 = tf.convert_to_tensor(val_x2, dtype=tf.float32)      # Shape: (val_N, T, V, C2)
    test_x2 = tf.convert_to_tensor(test_x2, dtype=tf.float32)    # Shape: (test_N, T, V, C2)
    
    train_y = tf.convert_to_tensor(train_y, dtype=tf.float32)    # Shape: (train_N, 1)
    val_y = tf.convert_to_tensor(val_y, dtype=tf.float32)        # Shape: (val_N, 1)
    test_y = tf.convert_to_tensor(test_y, dtype=tf.float32)      # Shape: (test_N, 1)
    
    # Reshape labels if needed (ensure 2D for compatibility)
    if len(train_y.shape) == 1:
        train_y = tf.expand_dims(train_y, axis=-1)  # Shape: (train_N, 1)
        val_y = tf.expand_dims(val_y, axis=-1)      # Shape: (val_N, 1)
        test_y = tf.expand_dims(test_y, axis=-1)    # Shape: (test_N, 1)
    
    # Create TensorFlow datasets
    def create_tf_dataset(x1, x2, y, shuffle_buffer=None):
        """Create a tf.data.Dataset from the data"""
        # Dataset yields ((x1, x2), y) where x1: (T, V, C1), x2: (T, V, C2), y: (1)
        dataset = tf.data.Dataset.from_tensor_slices(((x1, x2), y))
        if shuffle_buffer:
            dataset = dataset.shuffle(buffer_size=shuffle_buffer)
        return dataset
    
    # Calculate shuffle buffer sizes (typically 10x batch_size or full dataset size)
    train_buffer = min(len(train_y), 10 * batch_size)
    val_buffer = min(len(val_y), 10 * batch_size)
    
    # Create datasets
    train_dataset = create_tf_dataset(train_x1, train_x2, train_y, shuffle_buffer=train_buffer)  # Batches of ((batch_x1, batch_x2), batch_y)
    val_dataset = create_tf_dataset(val_x1, val_x2, val_y, shuffle_buffer=val_buffer)
    test_dataset = create_tf_dataset(test_x1, test_x2, test_y, shuffle_buffer=None)
    
    # Batch the datasets
    train_dataset = train_dataset.batch(batch_size, drop_remainder=False)  # Batches: ((batch_x1, batch_x2), batch_y), shapes: ((B, T, V, C1), (B, T, V, C2)), (B, 1)
    val_dataset = val_dataset.batch(batch_size, drop_remainder=False)
    test_dataset = test_dataset.batch(batch_size, drop_remainder=False)
    
    # Prefetch for performance
    train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
    val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)
    
    # Print dataset information
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_y)} samples")
    print(f"  Validation: {len(val_y)} samples")
    print(f"  Test: {len(test_y)} samples")
    print(f"  Input shapes: x1 {train_x1.shape[1:]}, x2 {train_x2.shape[1:]}")  # x1: (T, V, C1), x2: (T, V, C2)
    print(f"  Output shape: {train_y.shape[1:] if len(train_y.shape) > 1 else 1}")  # y: (1,)
    
    return train_dataset, val_dataset, test_dataset, data_loader  # Datasets yield batched data
