"""
Tests for Research Data Management Module
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from active_inference.research.data_management import (
    DataCollectionConfig,
    DataFormat,
    DataManager,
    DataMetadata,
    DataSecurityLevel,
)


class TestResearchDataManagement(unittest.TestCase):
    """Test research data management functionality"""

    def setUp(self):
        """Set up test environment"""
        self.test_dir = Path(tempfile.mkdtemp())
        self.config = {
            "auto_validate": True,
            "backup_enabled": True,
            "compression_enabled": False,
        }
        self.data_manager = DataManager(self.test_dir, self.config)

    def tearDown(self):
        """Clean up test environment"""
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_data_manager_initialization(self):
        """Test data manager initialization"""
        self.assertIsNotNone(self.data_manager)
        self.assertEqual(self.data_manager.base_dir, self.test_dir)
        self.assertEqual(self.data_manager.config, self.config)

        # Check that directories were created
        expected_dirs = [
            "raw_data",
            "processed_data",
            "validated_data",
            "metadata",
            "backups",
        ]
        for dir_name in expected_dirs:
            dir_path = self.test_dir / dir_name
            self.assertTrue(dir_path.exists())
            self.assertTrue(dir_path.is_dir())

    def test_collection_config_validation(self):
        """Test collection configuration validation"""
        # Valid configuration
        valid_config = DataCollectionConfig(
            source_type="simulation", collection_method="automated_sampling"
        )
        self.assertIsNotNone(valid_config)

        # Invalid configuration (missing required fields)
        try:
            DataCollectionConfig(
                source_type="", collection_method="test"  # Empty required field
            )
            # This should raise an error when used
        except Exception:
            pass  # Expected

    def test_metadata_creation(self):
        """Test metadata creation"""
        config = DataCollectionConfig(
            source_type="simulation", collection_method="test_collection"
        )

        test_data = {"test": "data", "values": [1, 2, 3]}

        metadata = self.data_manager._create_metadata("test_dataset", config, test_data)

        self.assertIsInstance(metadata, DataMetadata)
        self.assertEqual(metadata.dataset_id, "test_dataset")
        self.assertEqual(metadata.name, "test_collection")
        self.assertEqual(metadata.format, DataFormat.JSON)
        self.assertEqual(metadata.security_level, DataSecurityLevel.INTERNAL)
        self.assertIsInstance(metadata.created_at, datetime)
        self.assertEqual(metadata.created_by, "system")
        self.assertGreater(metadata.size_bytes, 0)
        self.assertIsInstance(metadata.checksum, str)
        self.assertGreater(len(metadata.checksum), 0)

    def test_data_storage_and_retrieval(self):
        """Test data storage and retrieval"""
        dataset_id = "test_retrieval"
        test_data = {
            "experiment_id": "exp_001",
            "parameters": {"learning_rate": 0.01, "epochs": 100},
            "results": {"accuracy": 0.95, "loss": 0.05},
        }

        # Store data
        self.data_manager._store_json_data(dataset_id, test_data)

        # Check file was created
        file_path = self.test_dir / "processed_data" / f"{dataset_id}.json"
        self.assertTrue(file_path.exists())

        # Verify file contents
        with open(file_path, "r") as f:
            stored_data = json.load(f)

        self.assertEqual(stored_data, test_data)

    def _source_file(self, data=None):
        source = self.test_dir / "source.json"
        source.write_text(json.dumps(data or {"values": [1, 2, 3]}))
        return str(source)

    def test_dataset_operations(self):
        """Test dataset operations"""
        # Initially no datasets
        datasets = self.data_manager.list_datasets()
        self.assertEqual(len(datasets), 0)

        # Add a dataset
        config = DataCollectionConfig(
            source_type="simulation",
            collection_method="test_method",
            source_path=self._source_file(),
        )

        dataset_id = self.data_manager.collect_data(config)
        self.assertIsNotNone(dataset_id)

        # Check dataset was added
        datasets = self.data_manager.list_datasets()
        self.assertEqual(len(datasets), 1)
        self.assertEqual(datasets[0].dataset_id, dataset_id)

        # Test retrieval
        retrieved_data = self.data_manager.get_dataset(dataset_id)
        self.assertEqual(retrieved_data, {"values": [1, 2, 3]})

        # Test validation
        validation = self.data_manager.validate_dataset_integrity(dataset_id)
        self.assertTrue(validation["valid"])
        self.assertIn("metadata", validation)

    def test_data_validation(self):
        """Test data validation functionality"""
        # Test with valid data
        valid_data = {"experiment": "test", "results": [1, 2, 3]}

        validation_rules = {"required_format": "dict", "min_size": 1}

        result = self.data_manager._validate_data(valid_data, validation_rules)
        self.assertTrue(result["valid"])
        self.assertEqual(len(result["issues"]), 0)

        # Test with invalid data (empty)
        invalid_data = {}
        result = self.data_manager._validate_data(invalid_data, validation_rules)
        self.assertFalse(result["valid"])
        self.assertGreater(len(result["issues"]), 0)

    def test_data_preprocessing(self):
        """Test data preprocessing functionality"""
        raw_data = {"values": [1, 2, 3, 4, 5]}

        # Test normalization
        normalized = self.data_manager._normalize_data(raw_data)
        self.assertEqual(normalized, {"values": [0.0, 0.25, 0.5, 0.75, 1.0]})

        # Test filtering
        filtered = self.data_manager._filter_data(
            {"a": 1, "b": None, "values": [1, None, 3]}
        )
        self.assertEqual(filtered, {"a": 1, "values": [1, 3]})

        # Test transformation
        transformed = self.data_manager._transform_data(
            {"values": (1, 2), "items": {3}}
        )
        self.assertEqual(transformed, {"values": [1, 2], "items": [3]})

    def test_data_quality_checks(self):
        """Test data quality checking"""
        # Test missing values check
        data_with_missing = {"a": 1, "b": None, "c": 3}
        self.assertTrue(self.data_manager._has_missing_values(data_with_missing))
        self.assertFalse(self.data_manager._has_missing_values({"a": 1}))

        # Test outliers check
        data_with_outliers = {"values": [1, 2, 3, 1000, 4, 5]}  # 1000 is outlier
        self.assertTrue(self.data_manager._has_outliers(data_with_outliers))
        self.assertFalse(self.data_manager._has_outliers({"values": [1, 2, 3, 4]}))

    def test_backup_functionality(self):
        """Test backup functionality"""
        # Create a dataset first
        config = DataCollectionConfig(
            source_type="simulation",
            collection_method="backup_test",
            source_path=self._source_file(),
        )

        dataset_id = self.data_manager.collect_data(config)
        self.assertIsNotNone(dataset_id)

        # Create backup
        backup_path = self.data_manager.backup_dataset(dataset_id)
        self.assertIsNotNone(backup_path)
        self.assertTrue(backup_path.exists())
        self.assertTrue(backup_path.is_file())
        self.assertIn(dataset_id, backup_path.name)

    def test_checksum_calculation(self):
        """Test checksum calculation"""
        test_data = {"test": "data", "values": [1, 2, 3]}

        # Calculate checksum twice
        checksum1 = self.data_manager._calculate_checksum(test_data)
        checksum2 = self.data_manager._calculate_checksum(test_data)

        # Should be identical
        self.assertEqual(checksum1, checksum2)
        self.assertIsInstance(checksum1, str)
        self.assertGreater(len(checksum1), 0)

        # Different data should have different checksums
        different_data = {"test": "different", "values": [4, 5, 6]}
        checksum3 = self.data_manager._calculate_checksum(different_data)
        self.assertNotEqual(checksum1, checksum3)


if __name__ == "__main__":
    unittest.main()
