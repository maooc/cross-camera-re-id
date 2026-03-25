# -*- coding: utf-8 -*-
"""
pytest配置和fixtures
"""
import os
import sys
import pytest
import numpy as np
from PIL import Image
import torch
import supervision as sv

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 固定随机种子以保证测试可复现
np.random.seed(42)
torch.manual_seed(42)


@pytest.fixture
def sample_image():
    """生成一个示例图像（224x224 RGB）"""
    return np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def small_image():
    """生成一个小图像（64x64 RGB）"""
    return np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)


@pytest.fixture
def sample_detections():
    """生成示例检测结果"""
    xyxy = np.array([
        [10, 10, 50, 50],
        [60, 60, 100, 100],
        [20, 80, 60, 120]
    ], dtype=np.float32)
    
    confidence = np.array([0.9, 0.85, 0.95], dtype=np.float32)
    class_id = np.array([0, 0, 0], dtype=np.int32)
    
    return sv.Detections(
        xyxy=xyxy,
        confidence=confidence,
        class_id=class_id
    )


@pytest.fixture
def empty_detections():
    """生成空的检测结果"""
    return sv.Detections.empty()


@pytest.fixture
def sample_features():
    """生成示例特征向量"""
    return np.random.randn(5, 256).astype(np.float32)


@pytest.fixture
def single_feature():
    """生成单个特征向量"""
    return np.random.randn(256).astype(np.float32)


@pytest.fixture
def model_device():
    """获取可用的设备"""
    if torch.cuda.is_available():
        return "cuda:0"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@pytest.fixture
def dummy_dataset_dir():
    """返回dummy数据集目录"""
    return os.path.join(os.path.dirname(__file__), "fixtures", "data")


@pytest.fixture
def create_dummy_images(dummy_dataset_dir):
    """创建dummy图像数据集"""
    os.makedirs(dummy_dataset_dir, exist_ok=True)
    
    # 为3个ID创建图像，每个ID4张图片
    num_ids = 3
    images_per_id = 4
    
    for person_id in range(num_ids):
        person_dir = os.path.join(dummy_dataset_dir, f"person_{person_id}")
        os.makedirs(person_dir, exist_ok=True)
        
        for img_idx in range(images_per_id):
            # 创建带有人物ID特征的图像（不同ID有不同的颜色基调）
            base_color = [
                (person_id * 80) % 256,
                ((person_id + 1) * 60) % 256,
                ((person_id + 2) * 70) % 256
            ]
            
            img_data = np.full((128, 64, 3), base_color, dtype=np.uint8)
            # 添加一些噪声使图像不完全相同
            noise = np.random.randint(-20, 21, img_data.shape, dtype=np.int16)
            img_data = np.clip(img_data + noise, 0, 255).astype(np.uint8)
            
            img_path = os.path.join(person_dir, f"image_{img_idx}.jpg")
            Image.fromarray(img_data).save(img_path)
    
    return dummy_dataset_dir
