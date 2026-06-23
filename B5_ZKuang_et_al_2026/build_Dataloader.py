import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import warnings

class Dataloader:
    def __init__(self, random_seed=42, x_columns_names=['joint_positions', 'joint_orientations'], 
                 y_columns_name='cTS', split_column_name='Split', num_channels=[3,4], val_flag=True):
        """
        Dataloader for preprocessing and splitting sequential data.
        
        Parameters:
        -----------
        random_seed : int, default=42
            Random seed for reproducibility of train/validation/test splits.
        x_columns_names : str or list of str, default=['joint_positions', 'joint_orientations']
            Column name(s) for input features (joint positions and orientations). Can be a single string 
            or a list of strings when multiple input feature columns exist.
        y_columns_name : str, default='cTS'
            Column name for the target variable to predict.
        split_column_name : str, default='Split'
            Column name indicating predefined data split (0=train, 1=test). If this column
            doesn't exist, random splitting will be performed.
        num_channels : int or list, default=[3,4]
            Number of channels to keep from each feature column. If list, must match the length of x_columns_names.
            Here: 3 channels for joint_positions, 4 channels for joint_orientations.
            If int, same value is applied to all columns.
        val_flag : bool, default=True
            Whether to include a validation set in the output. If False, only train and
            test sets are returned.
        """
        self.random_seed = random_seed
        
        # Ensure x_columns_names is always a list for consistent processing
        self.x_columns_names = [x_columns_names] if isinstance(x_columns_names, str) else x_columns_names
        self.y_columns_name = y_columns_name
        self.split_column_name = split_column_name
        self.val_flag = val_flag
        
        # Normalize num_channels to a list matching the number of input columns
        if isinstance(num_channels, int):
            # Apply the same channel count to all columns
            self.num_channels = [num_channels] * len(self.x_columns_names)
        elif isinstance(num_channels, list):
            # Validate list length matches number of columns
            assert len(num_channels) == len(self.x_columns_names), \
                f"Length of num_channels list ({len(num_channels)}) must match length of x_columns_names ({len(self.x_columns_names)})"
            self.num_channels = num_channels
        else:
            raise ValueError("num_channels must be either int or list")
        
        # Initialize scalers based on paper specifications
        self.scalers_x = {
            'joint_positions': None,  # For x, y, z coordinates
            'joint_orientations': None  # No scaling for quaternions
        }
        self.scaler_y = StandardScaler()  # StandardScaler for target variable
        
        # Storage for processed datasets
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        # Keep reference to original data for debugging and index operations
        self.data = None
        
        # Suppress pandas warning about chained assignment for cleaner output
        # warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)
    
    def preprocess_and_split(self, data):
        """
        Preprocess data by scaling and splitting into train/val/test sets.
        
        For each input column, the data is expected to have shape (n_sequences, time_steps, joints, channels).
        The specified number of channels is extracted and standardized independently per column.
        For example: joint_positions uses 3 channels (x, y, z), joint_orientations uses 4 (quaternion: x, y, z, w).
        
        Parameters:
        -----------
        data : pandas DataFrame
            Input data containing the specified columns. Each cell in the feature columns
            should contain a numpy array of shape (time_steps, joints, channels).
            
        Returns:
        --------
        tuple : (X_train, X_val, X_test, y_train, y_val, y_test)
            Preprocessed and split datasets. Validation sets are None if val_flag=False.
        """
        # Work on a copy to avoid modifying the original input data
        self.data = data.copy()
        
        # Process each input column independently with its channel configuration
        scaled_X_data = []
        
        # For input features (X)
        for col, n_channels in zip(self.x_columns_names, self.num_channels):
            # Convert column of arrays to a single numpy array
            # Expected shape: (num_sequences, T, J, C)
            X_col = np.stack(self.data[col].values)
            
            # Validate channel availability
            assert X_col.shape[-1] >= n_channels, \
                f"Column '{col}' has {X_col.shape[-1]} channels but {n_channels} were requested. " \
                f"Please reduce num_channels for this column or provide data with more channels."
            
            # Select only the requested channels (first n_channels)
            X_col = X_col[:, :, :, :n_channels]
            
            # Apply scaling based on column type (paper specifications)
            if col == 'joint_positions':
                num_sequences, num_timesteps, num_joints, num_channels = X_col.shape
                # Reshape to 2D for scaling: (num_sequences * num_timesteps * num_joints, num_channels)
                if self.scalers_x[col] is not None:
                    X_reshaped = X_col.reshape(-1, num_channels)
                    X_scaled = self.scalers_x[col].fit_transform(X_reshaped)
                    # Restore original shape after scaling
                    X_scaled = X_scaled.reshape(num_sequences, num_timesteps, num_joints, num_channels)
                else:
                    X_scaled = X_col  # No scaling if scaler is None (shouldn't happen for this column)
                    print(f"Warning: No scaling rule defined for column '{col}'. Using identity scaling.")
                
            elif col == 'joint_orientations':
                num_sequences, num_timesteps, num_joints, num_channels = X_col.shape
                # Reshape to 2D for scaling: (num_sequences * num_timesteps * num_joints, num_channels)
                if self.scalers_x[col] is not None:
                    X_reshaped = X_col.reshape(-1, num_channels)
                    X_scaled = self.scalers_x[col].fit_transform(X_reshaped)
                    # Restore original shape after scaling
                    X_scaled = X_scaled.reshape(num_sequences, num_timesteps, num_joints, num_channels)
                else:
                    X_scaled = X_col
                    print(f"Warning: No scaling rule defined for column '{col}'. Using identity scaling.")
            # else:
            #     # Default fallback for any other columns (shouldn't happen with current config)
            #     print(f"Warning: No scaling rule defined for column '{col}'. Using identity scaling.")
            #     X_scaled = X_col
            
            # Store scaled data for this column
            scaled_X_data.append(X_scaled)
            
            # Update DataFrame with scaled values for potential later use
            self.data.loc[:, col] = list(X_scaled)

        
        # Combine multiple input columns by concatenating along channel dimension
        if len(scaled_X_data) > 1:
            # Final shape: (num_sequences, T, J, sum_of_channels_across_columns)
            # For default config: 3 (positions) + 4 (orientations) = 7 total channels
            combined_X = np.concatenate(scaled_X_data, axis=-1)
        else:
            combined_X = scaled_X_data[0]
        
        # # Process target variable
        y = np.stack(self.data[self.y_columns_name].values).astype(np.float32)
        
        # Standardize target (reshape to 2D for sklearn compatibility)
        y_reshaped = y.reshape(-1, 1)
        y_scaled = self.scaler_y.fit_transform(y_reshaped)
        
        # Restore original shape (1D sequence)
        y_scaled = y_scaled.reshape(-1)
        self.data.loc[:, self.y_columns_name] = y_scaled
        
        # -------------------------------
        # Train/Validation/Test Split
        # -------------------------------
        X_data = combined_X
        y_data = y_scaled
        
        # Determine split indices based on available information
        if self.split_column_name in self.data.columns:
            # Use predefined split column if it exists
            idx = self.get_split_indices_with_column_name()
        else:
            # Otherwise perform random splitting
            idx = self.get_split_indices()
        
        # Extract datasets using the computed indices
        # Note: idx values can be numpy arrays, lists, or None
        # Convert DataFrame index values to positional indices
        # Create a mapping from original index to position
        index_to_position = {idx: pos for pos, idx in enumerate(self.data.index)}
        
        # Convert the index values to positional indices
        train_pos = [index_to_position[i] for i in idx['train']] if idx['train'] is not None else None
        val_pos = [index_to_position[i] for i in idx['val']] if self.val_flag and idx['val'] is not None else None
        test_pos = [index_to_position[i] for i in idx['test']] if idx['test'] is not None else None
        
        # Use positional indices for numpy array indexing
        self.X_train = X_data[train_pos] if train_pos is not None else None
        self.X_val = X_data[val_pos] if self.val_flag and val_pos is not None else None
        self.X_test = X_data[test_pos] if test_pos is not None else None
        
        self.y_train = y_data[train_pos] if train_pos is not None else None
        self.y_val = y_data[val_pos] if self.val_flag and val_pos is not None else None
        self.y_test = y_data[test_pos] if test_pos is not None else None


        self.y_train = self.y_train.reshape(-1, 1)
        self.y_val   = self.y_val.reshape(-1, 1) if self.val_flag and val_pos is not None else None
        self.y_test  = self.y_test.reshape(-1, 1)
                
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    
    def get_split_indices(self):
        """
        Generate random train/validation/test indices when no predefined split column exists.
        
        Uses a two-stage split:
        1. Split data into 80% train+val and 20% test
        2. If val_flag=True, split train+val into 80% train and 20% val (resulting in 64% train, 16% val, 20% test)
        
        Returns:
        --------
        dict : Dictionary containing indices for train, validation, and test splits.
               'val' is None if val_flag=False.
        """
        if self.data is None:
            raise ValueError("Data not processed yet. Call preprocess_and_split first.")
        
        # Get all indices as a list (train_test_split works with lists)
        all_indices = self.data.index.tolist()
        
        # First split: separate test set (20%)
        train_val_idx, test_idx = train_test_split(
            all_indices,
            test_size=0.2,
            shuffle=True,
            random_state=self.random_seed
        )
        
        # Second split: separate validation set from training data if requested
        if self.val_flag:
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=0.2,  # 20% of train_val = 16% of total data
                shuffle=True,
                random_state=self.random_seed
            )
            # Convert to numpy arrays for consistent indexing with the other method
            return {
                'train': np.array(train_idx),
                'val': np.array(val_idx),
                'test': np.array(test_idx)
            }
        else:
            # Return combined train+val as training set when no validation is needed
            return {
                'train': np.array(train_val_idx),
                'val': None,
                'test': np.array(test_idx)
            }
    
    def get_split_indices_with_column_name(self):
        """
        Extract split indices based on the predefined split column in the data.
        
        The split column should contain:
        - 0 for training/validation samples
        - 1 for test samples
        
        If val_flag=True, the training/validation samples are further split randomly.
        
        Returns:
        --------
        dict : Dictionary containing indices for train, validation, and test splits.
               'val' is None if val_flag=False.
        """
        # Get boolean masks from split column
        train_val_mask = self.data[self.split_column_name] == 0
        test_mask = self.data[self.split_column_name] == 1

        # Extract indices where masks are True and convert to numpy array for consistency
        train_val_idx = self.data.index[train_val_mask].to_numpy()
        test_idx = self.data.index[test_mask].to_numpy()

        # Further split train_val into train and validation if requested
        if self.val_flag:
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=0.2,  # 20% of train_val
                shuffle=True,
                random_state=self.random_seed
            )
            # train_test_split already returns numpy arrays
            return {
                'train': train_idx,
                'val': val_idx,
                'test': test_idx
            }
        else:
            return {
                'train': train_val_idx,
                'val': None,
                'test': test_idx
            }

    def inverse_transform_y(self, y_scaled):
        """
        Convert standardized target values back to their original scale.
        
        Parameters:
        -----------
        y_scaled : numpy array
            Standardized target values to be inverse-transformed.
            
        Returns:
        --------
        numpy array : Target values in their original scale, with the same shape as input.
        """
        if self.scaler_y is None:
            raise ValueError("Scaler not fitted yet. Call preprocess_and_split first.")
        
        # Preserve original shape for restoration after inverse transform
        original_shape = y_scaled.shape
        
        # Reshape to 2D for sklearn compatibility
        y_reshaped = y_scaled.reshape(-1, 1)
        y_original = self.scaler_y.inverse_transform(y_reshaped)
        
        # Restore original shape
        return y_original.reshape(original_shape)

    
    def get_dataloader_summary(self):
        """
        Generate a summary of the processed data and preprocessing configuration.
        
        Returns:
        --------
        dict : Dictionary containing:
               - 'data_shapes': Shapes of all train/val/test datasets
               - 'channel_summary': Channels used per input column and their scalers
        """
        shapes = {}
        if self.X_train is not None:
            shapes['X_train'] = self.X_train.shape
        if self.X_val is not None:
            shapes['X_val'] = self.X_val.shape
        if self.X_test is not None:
            shapes['X_test'] = self.X_test.shape
        if self.y_train is not None:
            shapes['y_train'] = self.y_train.shape
        if self.y_val is not None:
            shapes['y_val'] = self.y_val.shape
        if self.y_test is not None:
            shapes['y_test'] = self.y_test.shape
            
        channel_summary = {}
        for col, n_channels in zip(self.x_columns_names, self.num_channels):
            channel_summary[col] = {
                'channels_used': n_channels,
                'scaler': self.scalers_x[col]  # Note: scaler may not be fitted yet
            }

        return {
            'data_shapes': shapes,
            'channel_summary': channel_summary
        }