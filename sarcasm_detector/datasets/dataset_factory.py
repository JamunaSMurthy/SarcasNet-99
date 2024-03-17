"""
Factory for creating dataset instances
"""

from typing import Dict, Optional
from .base_dataset import BaseDataset
from .mustard_dataset import MUStARDDataset
from .sarc_dataset import SARCDataset, SARCTEDxDataset, SARCGIFDataset


class DatasetFactory:
    """Factory for creating dataset instances"""
    
    # Registry of available datasets
    DATASETS = {
        'mustard': MUStARDDataset,
        'sarc': SARCDataset,
        'sarc_tedx': SARCTEDxDataset,
        'sarc_gif': SARCGIFDataset,
    }
    
    @classmethod
    def create_dataset(cls,
                      dataset_name: str,
                      root_path: str,
                      split: str = 'train',
                      **kwargs) -> BaseDataset:
        """
        Create a dataset instance
        
        Args:
            dataset_name: Name of dataset ('mustard', 'sarc', 'sarc_tedx', 'sarc_gif')
            root_path: Path to dataset root
            split: 'train', 'val', or 'test'
            **kwargs: Additional dataset-specific arguments
            
        Returns:
            Dataset instance
            
        Raises:
            ValueError: If dataset not found
        """
        dataset_name = dataset_name.lower()
        
        if dataset_name not in cls.DATASETS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available: {list(cls.DATASETS.keys())}"
            )
        
        dataset_class = cls.DATASETS[dataset_name]
        return dataset_class(root_path=root_path, split=split, **kwargs)
    
    @classmethod
    def create_multi_dataset(cls,
                            dataset_configs: Dict[str, Dict]) -> Dict[str, BaseDataset]:
        """
        Create multiple datasets from configurations
        
        Args:
            dataset_configs: Dict mapping dataset names to config dicts
                             Each config should have 'path' and 'split' keys
                             
        Returns:
            Dictionary mapping dataset names to dataset instances
            
        Example:
            configs = {
                'mustard': {'path': 'data/mustard', 'split': 'train'},
                'sarc_gif': {'path': 'data/sarc_gif', 'split': 'train'}
            }
            datasets = DatasetFactory.create_multi_dataset(configs)
        """
        datasets = {}
        
        for name, config in dataset_configs.items():
            path = config.get('path')
            split = config.get('split', 'train')
            
            if not path:
                raise ValueError(f"Missing 'path' in config for {name}")
            
            # Extract dataset-specific kwargs
            kwargs = {k: v for k, v in config.items() 
                     if k not in ['path', 'split', 'dataset_name']}
            
            dataset_name = config.get('dataset_name', name)
            datasets[name] = cls.create_dataset(dataset_name, path, split, **kwargs)
        
        return datasets
    
    @classmethod
    def list_available_datasets(cls) -> list:
        """Get list of available datasets"""
        return list(cls.DATASETS.keys())
    
    @classmethod
    def register_dataset(cls, name: str, dataset_class: type) -> None:
        """
        Register a custom dataset class
        
        Args:
            name: Name to register dataset under
            dataset_class: Dataset class (should inherit from BaseDataset)
        """
        if not issubclass(dataset_class, BaseDataset):
            raise TypeError("Dataset class must inherit from BaseDataset")
        
        cls.DATASETS[name.lower()] = dataset_class
