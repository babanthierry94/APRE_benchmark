import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
import numpy as np

# 2. Function to Calculate FLOPs and MACs
def get_flops_and_macs(model):
    try:
        # Handle both single-input and multi-input models
        if isinstance(model.input_shape, list):
            # Multi-input model
            input_specs = [tf.TensorSpec([1] + list(shape[1:]), model.dtype) for shape in model.input_shape]
            forward_pass = tf.function(lambda *inputs: model(inputs))
            concrete_func = forward_pass.get_concrete_function(*input_specs)
        else:
            # Single-input model
            input_spec = tf.TensorSpec([1] + list(model.input_shape[1:]), model.dtype)
            forward_pass = tf.function(lambda x: model(x))
            concrete_func = forward_pass.get_concrete_function(input_spec)
        
        # Convert variables to constants
        frozen_func = convert_variables_to_constants_v2(concrete_func)
        
        # Profile the graph to find total floating point operations (FLOPs)
        run_meta = tf.compat.v1.RunMetadata()
        # Get options and modify to suppress output
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts['output'] = 'none'  # Suppress verbose output
        
        flops_profile = tf.compat.v1.profiler.profile(
            graph=frozen_func.graph, run_meta=run_meta, cmd='op', options=opts
        )
        
        # Total FLOPs
        flops = flops_profile.total_float_ops if flops_profile is not None else 0
        
        # As a standard convention, 1 MAC (Multiply-Accumulate) = 2 FLOPs 
        # (One multiplication + one addition)
        macs = flops // 2
        
        return flops, macs
    
    except (ValueError, tf.errors.InvalidArgumentError) as e:
        # Known issue with LSTM/RNN layers in TensorFlow graph conversion
        print(f"Warning: Could not calculate FLOPs/MACs due to TensorFlow graph conversion issue.")
        print(f"This is a known limitation with LSTM/RNN layers. Returning 0 for both metrics.")
        return 0, 0

# 3. Function to Calculate Parameters and Weights
def get_model_stats(model):
    # Calculate Parameters
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = sum([tf.size(w).numpy() for w in model.non_trainable_weights])
    total_params = trainable_params + non_trainable_params
    
    # Calculate Weight/Size on disk
    # This loop dynamically checks the actual data type size of each layer's weights
    total_bytes = 0
    for weight in model.weights:
        num_elements = tf.size(weight).numpy()
        # Get the byte size of the dtype
        dtype = weight.dtype
        try:
            # Try to convert TensorFlow dtype to numpy dtype
            bytes_per_element = dtype.as_numpy_dtype().itemsize
        except AttributeError:
            # Fallback: use np.dtype to handle string or other formats
            bytes_per_element = np.dtype(dtype).itemsize
        total_bytes += num_elements * bytes_per_element
        
    weight_mb = total_bytes / (1024 * 1024) # Convert bytes to MB
    
    return total_params, trainable_params, non_trainable_params, weight_mb