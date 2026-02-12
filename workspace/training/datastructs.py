import os
import numpy as np
import torch
from torch.utils.data import Dataset


class EMGGestureDataset(Dataset):
    def __init__(
        self, 
        input_dir: str, 
        target_subject_ids: list[int]
    ):
        if not os.path.isdir(input_dir):
            raise NotADirectoryError(
                f"Input directory {input_dir} does not exist."
            )
        
        if not target_subject_ids:
            raise ValueError("Target subject IDs list is empty.")
        
        _all_emg_power_segments: list[np.ndarray] = []
        _all_labels: list[np.ndarray] = []
        _all_counts: list[np.ndarray] = []
        _all_subject_ids: list[np.ndarray] = []
        _all_segment_ids: list[np.ndarray] = []
        _all_interval_indices: list[np.ndarray] = []
        
        for subject_id in target_subject_ids:
            input_path: str = os.path.join(
                input_dir, 
                f"S{subject_id}.npz"
            )
            
            if not os.path.isfile(input_path):
                raise FileNotFoundError(
                    f"Data file for subject {subject_id} not found at {input_path}"
                )
            
            print(f"Loading data for subject {subject_id} from {input_path}...")
            
            with np.load(input_path, allow_pickle=True) as loaded_file:
                # (Samples, Frequencies, Time, Channels)
                emg_power_segments: np.ndarray = \
                    loaded_file["emg_power_segments"]
                # (Samples, Frequencies, Time, Channels)
                # -> (Samples, Channels, Frequencies, Time)
                emg_power_segments = emg_power_segments.transpose(0, 3, 1, 2)
                # (Samples)
                labels: np.ndarray = loaded_file["labels"]
                # (Samples)
                counts: np.ndarray = loaded_file["counts"]
                # (Samples, 2)
                interval_indices: np.ndarray = \
                    loaded_file["interval_indices"]
            
            if emg_power_segments.shape[0] == 0:
                print(
                    f"Warning: No data found for subject {subject_id}."
                )
                continue
                
            _all_emg_power_segments.append(emg_power_segments)
            _all_labels.append(labels)
            _all_counts.append(counts)
            _all_interval_indices.append(interval_indices)
            
            _all_subject_ids.append(
                np.full(
                    labels.shape[0], 
                    subject_id, 
                    dtype=np.int64
                )
            )
            _all_segment_ids.append(
                np.arange(
                    labels.shape[0], 
                    dtype=np.int64
                )
            )
            
        if not _all_emg_power_segments:
            raise ValueError("No data found for the specified subjects.")
        
        # (Samples, Channels, Frequencies, Time)
        self.emg_power_segments: torch.Tensor = torch.tensor(
            np.concatenate(
                _all_emg_power_segments, 
                axis=0
            )
        )
        # (Samples)
        self.labels: torch.Tensor = torch.tensor(
            np.concatenate(
                _all_labels, 
                axis=0
            )
        )
        # (Samples)
        self.counts: torch.Tensor = torch.tensor(
            np.concatenate(
                _all_counts, 
                axis=0
            )
        )
        # (Samples)
        self.subject_ids: torch.Tensor = torch.tensor(
            np.concatenate(
                _all_subject_ids, 
                axis=0
            )
        )
        # (Samples)
        self.segment_ids: torch.Tensor = torch.tensor(
            np.concatenate(
                _all_segment_ids, 
                axis=0
            )
        )
        # (Samples, 2)
        self.interval_indices: torch.Tensor = torch.tensor(
            np.concatenate(
                _all_interval_indices, 
                axis=0
            )
        )
    
    
    def __len__(self) -> int:
        return self.emg_power_segments.shape[0]
    
    
    def __getitem__(
        self, 
        index: int
    ) -> tuple[
        torch.Tensor, 
        torch.Tensor, 
        torch.Tensor, 
        torch.Tensor, 
        torch.Tensor, 
        torch.Tensor
    ]:
        
        return (
            self.emg_power_segments[index], 
            self.labels[index], 
            self.counts[index], 
            self.subject_ids[index], 
            self.segment_ids[index], 
            self.interval_indices[index]
        )
        
        
        
                




