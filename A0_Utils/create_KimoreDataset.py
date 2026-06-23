import os
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional
import fnmatch
import numpy as np
import pandas as pd
import openpyxl

# Suppress openpyxl warnings for cleaner output
warnings.filterwarnings("ignore", module="openpyxl")

# Define the expected folder and file structure for the KiMoRe dataset
expected_structure = {
    'CG': {
        'Expert': {
            'exercise_folders': ['Es1', 'Es2', 'Es3', 'Es4', 'Es5'],
            'es_subfolders': {
                'Label': [
                    'ClinicalAssessment*.xlsx',
                    'SuppInfo*.xlsx'
                ],
                'Raw': [
                    'TimeStamp*.csv',
                    'JointPosition*.csv',
                    'JointOrientation*.csv',
                    'depth*.avi'
                ],
                'rgb': [
                    '*.mp4'
                ],
                'Script': [
                    '*'
                ]
            }
        },
        'NotExpert': {
            'exercise_folders': ['Es1', 'Es2', 'Es3', 'Es4', 'Es5'],
            'es_subfolders': {
                'Label': [
                    'ClinicalAssessment*.xlsx',
                    'SuppInfo*.xlsx'
                ],
                'Raw': [
                    'TimeStamp*.csv',
                    'JointPosition*.csv',
                    'JointOrientation*.csv',
                    'depth*.avi'
                ],
                'rgb': [
                    '*.mp4'
                ],
                'Script': [
                    '*'
                ]
            }
        }
    },
    'GPP': {
        'BackPain': {
            'exercise_folders': ['Es1', 'Es2', 'Es3', 'Es4', 'Es5'],
            'es_subfolders': {
                'Label': [
                    'ClinicalAssessment*.xlsx',
                    'SuppInfo*.xlsx'
                ],
                'Raw': [
                    'TimeStamp*.csv',
                    'JointPosition*.csv',
                    'JointOrientation*.csv',
                    'depth*.avi'
                ],
                'rgb': [
                    '*.mp4'
                ],
                'Script': [
                    '*'
                ]
            }
        },
        'Parkinson': {
            'exercise_folders': ['Es1', 'Es2', 'Es3', 'Es4', 'Es5'],
            'es_subfolders': {
                'Label': [
                    'ClinicalAssessment*.xlsx',
                    'SuppInfo*.xlsx'
                ],
                'Raw': [
                    'TimeStamp*.csv',
                    'JointPosition*.csv',
                    'JointOrientation*.csv',
                    'depth*.avi'
                ],
                'rgb': [
                    '*.mp4'
                ],
                'Script': [
                    '*'
                ]
            }
        },
        'Stroke': {
            'exercise_folders': ['Es1', 'Es2', 'Es3', 'Es4', 'Es5'],
            'es_subfolders': {
                'Label': [
                    'ClinicalAssessment*.xlsx',
                    'SuppInfo*.xlsx'
                ],
                'Raw': [
                    'TimeStamp*.csv',
                    'JointPosition*.csv',
                    'JointOrientation*.csv',
                    'depth*.avi'
                ],
                'rgb': [
                    '*.mp4'
                ],
                'Script': [
                    '*'
                ]
            }
        }
    }
}

class KiMoReProcessor:
    """
    End-to-end KiMoRe dataset loader, cleaner, windowizer, and saver.
    This class processes the KiMoRe dataset according to a predefined folder structure,
    cleans the data, creates windows, and saves the result as a pickle file.
    """

    def __init__(
        self,
        kimore_path: str,
        output_path: str = "kimore_windowed_dataset.pkl",
        random_seed: int = 42,
        window_size: int = 100,
        window_stride: int = 80,
        train_ratio: float = 0.8,
        num_joints: int = 25, # The KiMoRe dataset has 25 joints as kinnect skeleton.
        num_channels: int = 4, # (x, y, z, confidence) for positions; (qx, qy, qz, qw) for orientations.
        structure: dict = expected_structure
    ):
        """
        Initialize the KiMoReProcessor.

        Args:
            kimore_path (str): Path to the root directory of the KiMoRe dataset.
            output_path (str): Path to save the windowed dataset. Defaults to "kimore_windowed_dataset.pkl".
            random_seed (int): Random seed for reproducibility. Defaults to 42.
            window_size (int): Size of the sliding window. Defaults to 100.
            window_stride (int): Stride of the sliding window. Defaults to 80.
            train_ratio (float): Ratio of data to use for training. Defaults to 0.8.
            num_joints (int): Number of joints in the dataset. Defaults to 25.
            num_channels (int): Number of channels per joint. Defaults to 4.
            structure (dict): Expected folder and file structure. Defaults to `expected_structure`.
        """
        self.root = Path(kimore_path)
        self.output_path = output_path
        self.random_seed = random_seed
        self.window_size = window_size
        self.window_stride = window_stride
        self.train_ratio = train_ratio
        self.num_joints = num_joints
        self.num_channels = num_channels
        self.structure = structure
        self.exercises: List[Dict[str, Any]] = []
        self.df: Optional[pd.DataFrame] = None
        self.windowed_df: Optional[pd.DataFrame] = None
        self._validate_config()

    def run(self) -> pd.DataFrame:
        """
        Execute the full processing pipeline: load, clean, split, window, and save the dataset.

        Returns:
            pd.DataFrame: The windowed dataset.
        """
        self._load_exercises()
        self._build_dataframe()
        self._clean_dataframe()
        self._create_splits_stratified_by_length()
        # self._create_splits()
        # self._create_windows()
        # self._flatten_windows()
        self._save()
        return self.df if self.windowed_df is None else self.windowed_df

    def _validate_config(self):
        """
        Validate the configuration and dataset path.
        Raises:
            FileNotFoundError: If the dataset path does not exist.
            ValueError: If window_size, window_stride, or train_ratio are invalid.
        """
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset path not found: {self.root}")
        if self.window_stride <= 0 or self.window_size <= 0:
            raise ValueError("window_size and window_stride must be > 0")
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be in (0, 1)")

    def _load_exercises(self):
        """
        Load exercises from the dataset according to the expected structure.
        Now supports an additional subject folder between condition and exercise folders.
        """
        # GC, GPP
        for group, group_dict in self.structure.items():
            group_dir = self.root / group
            if not group_dir.exists():
                continue  # Skip if group directory does not exist
            # GC : Expert, NotExpert, GPP : BackPain, Parkinson, Stroke
            for condition, cond_dict in group_dict.items():
                condition_dir = group_dir / condition
                if not condition_dir.exists():
                    continue  # Skip if condition directory does not exist
                # Traverse all subject folders (e.g., E_ID1, E_ID2, etc.)
                for subject_dir in condition_dir.iterdir():
                    if not subject_dir.is_dir():
                        continue  # Skip non-directory files
                    for es_folder in cond_dict['exercise_folders']:
                        es_dir = subject_dir / es_folder
                        if not es_dir.exists():
                            continue  # Skip if exercise directory does not exist
                        record = self._load_single_exercise(es_dir, group, condition, cond_dict['es_subfolders'])
                        if record is not None:
                            self.exercises.append(record)
        if not self.exercises:
            raise RuntimeError("No valid exercises found")


    def _load_single_exercise(self, es_dir: Path, group: str, condition: str, es_subfolders: dict) -> Optional[Dict[str, Any]]:
        """
        Load a single exercise from its directory.

        Args:
            es_dir (Path): Path to the exercise directory.
            group (str): Group name (e.g., 'CG').
            condition (str): Condition name (e.g., 'Expert').
            es_subfolders (dict): Expected subfolder structure.

        Returns:
            Optional[Dict[str, Any]]: Dictionary containing exercise data, or None if invalid.
        """
        label_dir = es_dir / 'Label'
        raw_dir = es_dir / 'Raw'

        # Find JointPosition and JointOrientation CSV files
        pos = self._find_file(raw_dir, es_subfolders['Raw'], 'JointPosition')
        ori = self._find_file(raw_dir, es_subfolders['Raw'], 'JointOrientation')
        if pos is None or ori is None:
            return None  # Skip if required files are missing

        # Load joint data
        pos = self._load_csv(pos)
        ori = self._load_csv(ori)
        if min(len(pos), len(ori)) < self.window_size:  # Ensure min_frames matches window_size
            return None  # Skip if too few frames

        # Load metadata and clinical data
        metadata = self._load_metadata(label_dir, es_subfolders['Label'])
        clinical = self._load_clinical(label_dir, es_subfolders['Label'], es_dir.name)

        # # Extract subject ID and exercise number
        # subject_id = metadata.get("Subject ID", None)
        try:
            exercise = int(es_dir.name.replace("Es", ""))
        except ValueError:
            exercise = None

        return {
            # "subject_id": subject_id,
            # "Group": group,
            # "Sub-group": condition,
            "Exercise": exercise,
            "JointPosition": pos,
            "JointOrientation": ori,
            **clinical,
            **metadata,
        }

    def _find_file(self, folder: Path, patterns: List[str], key: str) -> Optional[Path]:
        """
        Find a file in a folder matching a pattern containing a key.

        Args:
            folder (Path): Path to the folder to search.
            patterns (List[str]): List of file patterns to match.
            key (str): Key to look for in the patterns.

        Returns:
            Optional[Path]: Path to the first matching file, or None if not found.
        """
        if not folder.exists():
            return None
        for pat in patterns:
            if key in pat:
                for f in folder.glob(pat):
                    return f
        return None

    def _load_csv(self, path: Path) -> np.ndarray:
        """
        Load a CSV file into a numpy array.

        Args:
            path (Path): Path to the CSV file.

        Returns:
            np.ndarray: Array containing the CSV data.
        """
        if path is None or not path.exists():
            return np.empty((0,))
        df = pd.read_csv(path, header=None, on_bad_lines="skip")
        data = []
        for _, row in df.iterrows():
            vals = pd.to_numeric(row, errors="coerce").dropna().values
            if len(vals):
                data.append(vals)
        return np.asarray(data)

    def _load_clinical(self, label_dir: Path, patterns: List[str], es_name: str) -> Dict[str, Any]:
        """
        Load clinical assessment data from an Excel file.

        Args:
            label_dir (Path): Path to the label directory.
            patterns (List[str]): List of file patterns to match.
            es_name (str): Name of the exercise directory.

        Returns:
            Dict[str, Any]: Dictionary containing clinical assessment data.
        """
        out = {"cTS": None, "cPO": None, "cCF": None}
        file = None
        for pat in patterns:
            if 'ClinicalAssessment' in pat:
                files = list(label_dir.glob(pat))
                if files:
                    file = files[0]
                    break
        if not file:
            return out

        try:
            exercise = int(es_name.replace("Es", ""))
        except ValueError:
            return out

        wb = openpyxl.load_workbook(file, data_only=True)
        sh = wb.active
        if 1 <= exercise <= 5:
            out["cTS"] = sh.cell(2, exercise + 1).value
            out["cPO"] = sh.cell(2, exercise + 6).value
            out["cCF"] = sh.cell(2, exercise + 11).value
        return out

    def _load_metadata(self, label_dir: Path, patterns: List[str]) -> Dict[str, Any]:
        """
        Load metadata from an Excel file.

        Args:
            label_dir (Path): Path to the label directory.
            patterns (List[str]): List of file patterns to match.

        Returns:
            Dict[str, Any]: Dictionary containing metadata.
        """
        meta = {}
        file = None
        for pat in patterns:
            if 'SuppInfo' in pat:
                files = list(label_dir.glob(pat))
                if files:
                    file = files[0]
                    break
        if not file:
            return meta

        wb = openpyxl.load_workbook(file, data_only=True)
        sh = wb.active
        for i in range(1, sh.max_column + 1):
            key = sh.cell(1, i).value
            val = sh.cell(2, i).value
            if key:
                meta[key] = val
        return meta

    def _build_dataframe(self):
        """
        Build a DataFrame from the loaded exercises.
        """
        self.df = pd.DataFrame(self.exercises)

    def _clean_dataframe(self):
        """
        Clean the DataFrame by dropping rows with missing joint data.
        """
        def is_empty(x):
            return (
                x is None
                or (isinstance(x, float) and pd.isna(x))
                or (hasattr(x, "__len__") and len(x) == 0)
            )
        
        df = self.df.copy()
        # Drop rows with any empty fields
        df = df[~df.apply(lambda row: row.apply(is_empty).any(), axis=1)]

        # Drop rows where frame counts do not match
        df = df[
            df["JointPosition"].apply(len)
            == df["JointOrientation"].apply(len)
        ]

        # Normalize Group column
        df["Group"] = df["Group"].astype(str)
        df["Group"] = df["Group"].replace({"CG_E": "E"})

        self.df = df.reset_index(drop=True)

    def _create_splits(self):
        """
        Create train/test splits for each group.
        """
        np.random.seed(self.random_seed)
        self.df["Split"] = -1
        for group, gdf in self.df.groupby("Group"):
            idx = gdf.index.to_numpy()
            np.random.shuffle(idx)
            cut = max(1, int(len(idx) * self.train_ratio))
            self.df.loc[idx[:cut], "Split"] = 0  # Train
            self.df.loc[idx[cut:], "Split"] = 1  # Test

    #============================== New methods for improved splitting and windowing ==============================
    def _create_splits_stratified_by_length(self):
        """
        Create train/test splits stratified by number of windows.
        Splits videos by sample count within each bucket.
        """
        np.random.seed(self.random_seed)
        self.df["Split"] = -1
        
        # Calculate number of windows for each video
        self.df['n_windows'] = self.df['JointPosition'].apply(len) // self.window_size
        
        for group, gdf in self.df.groupby("Group"):
            # Create buckets based on number of windows
            gdf_copy = gdf.copy()
            n_buckets = gdf_copy['n_windows'].max() + 1  # One bucket per window count
            gdf_copy['window_bucket'] = pd.cut(
                gdf_copy['n_windows'], 
                bins=n_buckets, 
                labels=False,
                include_lowest=True
            )
            
            train_indices = []
            test_indices = []
            
            for bucket, bdf in gdf_copy.groupby('window_bucket'):
                idx = bdf.index.to_numpy()
                np.random.shuffle(idx)
                
                # Split by sample count (train_ratio% of videos in this bucket go to train)
                n_train = max(1, int(len(idx) * self.train_ratio))
                
                train_indices.extend(idx[:n_train])
                test_indices.extend(idx[n_train:])
                
                # Print bucket statistics
                min_windows = bdf['n_windows'].min()
                max_windows = bdf['n_windows'].max()
                print(f"  Group {group}, Bucket {bucket} (windows: {min_windows}-{max_windows}): "
                    f"Train={n_train}/{len(idx)} samples ({n_train/len(idx):.1%})")
            
            # Assign splits
            self.df.loc[train_indices, "Split"] = 0  # Train
            self.df.loc[test_indices, "Split"] = 1   # Test
        
        # Remove temporary column
        self.df = self.df.drop(columns=['n_windows'], errors='ignore')
    #============================== End of new methods ==============================
    
    def _window(self, x: np.ndarray) -> List[np.ndarray]:
        """
        Create sliding windows from a numpy array.

        If the input sequence is too short to form at least one full window,
        it is repeat-padded. For longer sequences, minimal repeat-padding
        is applied so that only full windows are produced.

        Args:
            x (np.ndarray): Input array of shape (T, C).

        Returns:
            List[np.ndarray]: List of windowed arrays.
        """
        # n = len(x)

        # if n < self.window_size:
        #     pad_len = self.window_size - n
        # else:
        #     remainder = (n - self.window_size) % self.window_stride
        #     pad_len = (self.window_stride - remainder) % self.window_stride

        # if pad_len > 0:
        #     reps = int(np.ceil((n + pad_len) / n))
        #     x = np.tile(x, (reps, 1))[: n + pad_len]

        # out = []
        # for i in range(0, len(x) - self.window_size + 1, self.window_stride):
        #     w = x[i : i + self.window_size]
        #     if w.shape[1] == self.num_joints * self.num_channels:
        #         w = w.reshape(self.window_size, self.num_joints, self.num_channels)
        #     out.append(w)

        # return out

        n = len(x)
    
        # If sequence is too short for even one window, return empty list
        if n < self.window_size:
            return []
        
        out = []
        # When window_size == window_stride, windows don't overlap
        # We stop when we don't have enough data for another full window
        for i in range(0, n - self.window_size + 1, self.window_stride):
            w = x[i : i + self.window_size]
            if w.shape[1] == self.num_joints * self.num_channels:
                w = w.reshape(self.window_size, self.num_joints, self.num_channels)
            out.append(w)
        
        return out

    
    def _window_batch(self, data_list: List[np.ndarray]) -> List[List[np.ndarray]]:
        """
        Process multiple sequences in batch.
        
        Args:
            data_list (List[np.ndarray]): List of sequences to window.
        
        Returns:
            List[List[np.ndarray]]: List of windowed sequences for each input.
        """
        all_windows = []
        
        for seq in data_list:
            windows = self._window(seq)
            all_windows.append(windows)
        
        return all_windows

    def _create_windows(self):
        """
        Create windows using batch processing.
        """
        rows = []
        
        # Collect all sequences
        pos_sequences = []
        ori_sequences = []
        metadata = []
        
        for _, r in self.df.iterrows():
            n = min(len(r.JointPosition), len(r.JointOrientation))
            pos_sequences.append(r.JointPosition[:n])
            ori_sequences.append(r.JointOrientation[:n])
            metadata.append(r)
        
        # Process in batches
        pos_windows = self._window_batch(pos_sequences)
        ori_windows = self._window_batch(ori_sequences)
        
        # Combine results
        for meta, pos_w, ori_w in zip(metadata, pos_windows, ori_windows):
            for i in range(min(len(pos_w), len(ori_w))):
                row_dict = meta.drop(["JointPosition", "JointOrientation"]).to_dict()
                rows.append({
                    **row_dict,
                    "window_idx": i,
                    "joint_positions": pos_w[i],
                    "joint_orientations": ori_w[i],
                })
        
        self.windowed_df = pd.DataFrame(rows)

    def _save(self):
        """
        Save the windowed dataset to a pickle file.
        """
        if self.windowed_df is None:
            # raise RuntimeError("Windowed DataFrame is not created. Call _create_windows() first.")
            self.df.to_pickle(self.output_path)
            print(f"Saved dataset → {self.output_path}")
            print(f"Dataset Shape: {self.df.shape}")
            print(f"Dataset Columns: {self.df.columns.tolist()}")
            window_counts = self.df.groupby('Exercise').size()
            print("Number of rows per exercise:")
            print(window_counts)
            print("Dataset saved successfully.")
        else:
            self.windowed_df.to_pickle(self.output_path)
            print(f"Saved dataset → {self.output_path}")
            print(f"Dataset Shape: {self.windowed_df.shape}")
            print(f"Dataset Columns: {self.windowed_df.columns.tolist()}")
            window_counts = self.windowed_df.groupby('Exercise').size()
            print("Number of rows per exercise:")
            print(window_counts)
            print("Dataset saved successfully.")