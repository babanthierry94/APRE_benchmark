import tensorflow as tf
from keras import optimizers

def build_optimizer(network, optimizer, learning_rate):
    # Select and initialize the optimizer based on the type
    if optimizer == "sgd":
        optimizer = optimizers.SGD(learning_rate=learning_rate, momentum=0.9)  # Returns SGD optimizer instance
    elif optimizer == "adam":
        optimizer = optimizers.Adam(learning_rate=learning_rate)  # Returns Adam optimizer instance
    elif optimizer == "adamw":
        optimizer = optimizers.AdamW(learning_rate=learning_rate)  # Returns AdamW optimizer instance
    elif optimizer == "lion":
        optimizer = optimizers.Lion(learning_rate=learning_rate)  # Returns Lion optimizer instance
    elif optimizer == "adabelief":
        # Adabelief is not included in TensorFlow by default, you may need to implement it or use a third-party library
        raise NotImplementedError("Adabelief optimizer is not implemented. Please implement it or use a third-party library.")
    else:
        raise ValueError(f"Unsupported optimizer type: {optimizer}")
    
    return optimizer  # Returns the configured optimizer

# def build_optimizers(networks, optimizer_type, learning_rate):
#     optimizers_list = []
#     for network in networks:
#         if optimizer_type == "sgd":
#             optimizer = optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
#         elif optimizer_type == "adam":
#             optimizer = optimizers.Adam(learning_rate=learning_rate)
#         elif optimizer_type == "adamw":
#             optimizer = optimizers.AdamW(learning_rate=learning_rate)
#         elif optimizer_type == "lion":
#             optimizer = optimizers.Lion(learning_rate=learning_rate)
#         else:
#             raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
#         optimizers_list.append(optimizer)
#     return optimizers_list