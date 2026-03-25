import os
import sys
from pathlib import Path
from typing import Dict, Generator, List, Tuple

import numpy as np
import pytest
import torch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from reid_model import (
    ReIDModel,
    calculate_distance_matrix,
    parse_device_spec,
)


@pytest.fixture(scope="session")
def test_device() -> torch.device:
    return parse_device_spec("cpu")


@pytest.fixture(scope="session")
def dummy_image() -> np.ndarray:
    np.random.seed(42)
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return image


@pytest.fixture(scope="session")
def dummy_batch_images() -> np.ndarray:
    np.random.seed(42)
    batch = np.random.randint(0, 255, (8, 224, 224, 3), dtype=np.uint8)
    return batch


@pytest.fixture(scope="session")
def dummy_features() -> np.ndarray:
    np.random.seed(42)
    features = np.random.randn(10, 512).astype(np.float32)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    return features


@pytest.fixture(scope="session")
def dummy_features_pair() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(42)
    features1 = np.random.randn(5, 512).astype(np.float32)
    features1 = features1 / np.linalg.norm(features1, axis=1, keepdims=True)
    
    features2 = features1[:3].copy()
    features2 += np.random.randn(3, 512).astype(np.float32) * 0.1
    features2 = features2 / np.linalg.norm(features2, axis=1, keepdims=True)
    
    features2_extra = np.random.randn(2, 512).astype(np.float32)
    features2_extra = features2_extra / np.linalg.norm(features2_extra, axis=1, keepdims=True)
    features2 = np.vstack([features2, features2_extra])
    
    return features1, features2


@pytest.fixture(scope="session")
def dummy_detections() -> "sv.Detections":
    import supervision as sv
    
    np.random.seed(42)
    num_detections = 5
    
    xyxy = np.array([
        [100, 100, 200, 300],
        [250, 150, 350, 350],
        [400, 100, 500, 280],
        [50, 200, 150, 400],
        [500, 120, 600, 320],
    ], dtype=np.float32)
    
    confidence = np.random.uniform(0.7, 0.99, num_detections)
    class_id = np.zeros(num_detections, dtype=np.int32)
    
    return sv.Detections(
        xyxy=xyxy,
        confidence=confidence,
        class_id=class_id,
    )


@pytest.fixture(scope="session")
def empty_detections() -> "sv.Detections":
    import supervision as sv
    
    return sv.Detections(
        xyxy=np.empty((0, 4), dtype=np.float32),
        confidence=np.empty(0, dtype=np.float32),
        class_id=np.empty(0, dtype=np.int32),
    )


@pytest.fixture(scope="session")
def dummy_person_ids() -> List[int]:
    return [1, 1, 2, 2, 3]


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    fixtures_path = project_root / "tests" / "fixtures"
    fixtures_path.mkdir(parents=True, exist_ok=True)
    return fixtures_path


@pytest.fixture(scope="session")
def dummy_dataset_dir(fixtures_dir: Path) -> Path:
    from tests.fixtures.create_dummy_dataset import create_dummy_dataset
    
    dataset_dir = fixtures_dir / "dummy_dataset"
    
    if not dataset_dir.exists() or not (dataset_dir / "annotations.json").exists():
        create_dummy_dataset(
            output_dir=str(dataset_dir),
            num_persons=5,
            images_per_person=4,
            seed=42
        )
    
    return dataset_dir


@pytest.fixture(scope="session")
def light_reid_model(test_device: torch.device) -> Generator[ReIDModel, None, None]:
    try:
        model = ReIDModel.from_timm(
            model_name_or_checkpoint_path='resnet18.a1_in1k',
            device='cpu',
            get_pooled_features=True,
        )
        yield model
    except Exception as e:
        pytest.skip(f"无法加载轻量级ReID模型: {e}")


@pytest.fixture
def temp_checkpoint_dir(tmp_path: Path) -> Path:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    return checkpoint_dir


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test (fast, isolated)"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU"
    )
