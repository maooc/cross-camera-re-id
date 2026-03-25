#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pytest 配置文件和 fixtures
"""
import os
import sys
import json
import pytest
import numpy as np
import torch
from PIL import Image
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tests.fixtures.create_dummy_data import (
    create_dummy_dataset,
    create_dummy_detections,
    create_dummy_frame,
    create_dummy_person_image
)


# =============================================================================
# 路径 Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def project_root_dir():
    """返回项目根目录路径"""
    return project_root


@pytest.fixture(scope="session")
def fixtures_dir():
    """返回 fixtures 目录路径"""
    return Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def dummy_data_dir(fixtures_dir):
    """返回 dummy 数据目录路径，如果不存在则创建"""
    data_dir = fixtures_dir / "dummy_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


# =============================================================================
# 数据 Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def dummy_dataset(dummy_data_dir):
    """创建并返回 dummy 数据集信息"""
    info = create_dummy_dataset(
        str(dummy_data_dir),
        num_persons=5,
        images_per_person=4
    )
    return info


@pytest.fixture
def sample_image():
    """返回一个示例图片"""
    return create_dummy_person_image(size=(224, 224), person_id=0, image_idx=0)


@pytest.fixture
def sample_images_batch():
    """返回一批示例图片"""
    images = []
    for i in range(4):
        img = create_dummy_person_image(size=(224, 224), person_id=i % 2, image_idx=i)
        images.append(img)
    return images


@pytest.fixture
def sample_frame():
    """返回一个示例视频帧"""
    return create_dummy_frame(size=(480, 640), num_persons=2)


@pytest.fixture
def sample_detections():
    """返回示例检测结果"""
    return create_dummy_detections(num_detections=3, image_shape=(480, 640, 3))


@pytest.fixture
def empty_detections():
    """返回空的检测结果"""
    return np.array([], dtype=np.float32).reshape(0, 4)


# =============================================================================
# 模型 Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def device():
    """返回测试用的设备"""
    return torch.device("cpu")


@pytest.fixture(scope="session")
def small_reid_model(device):
    """创建一个小型的 ReID 模型用于测试"""
    from reid_model import ReIDModel
    
    # 使用轻量级模型
    model = ReIDModel.from_timm(
        model_name_or_checkpoint_path='resnet18',
        device=str(device)
    )
    return model


@pytest.fixture
def mock_model_output():
    """返回模拟的模型输出特征"""
    batch_size = 4
    feature_dim = 512
    return torch.randn(batch_size, feature_dim)


@pytest.fixture
def sample_features():
    """返回示例特征向量"""
    np.random.seed(42)
    return np.random.randn(5, 128).astype(np.float32)


# =============================================================================
# 配置 Fixtures
# =============================================================================

@pytest.fixture
def test_config():
    """返回测试配置"""
    return {
        "model_name": "resnet18",
        "device": "cpu",
        "batch_size": 4,
        "image_size": (224, 224),
        "similarity_threshold": 0.7,
        "max_disappeared": 30,
        "feature_history_size": 5,
    }


# =============================================================================
# 异常测试 Fixtures
# =============================================================================

@pytest.fixture
def invalid_image_array():
    """返回无效的图像数组"""
    return np.array([1, 2, 3])  # 不是有效的图像形状


@pytest.fixture
def mismatched_features():
    """返回维度不匹配的特征"""
    features1 = np.random.randn(3, 128).astype(np.float32)
    features2 = np.random.randn(3, 256).astype(np.float32)  # 不同维度
    return features1, features2


@pytest.fixture
def nan_features():
    """返回包含 NaN 的特征"""
    features = np.random.randn(3, 128).astype(np.float32)
    features[0, 0] = np.nan
    return features
