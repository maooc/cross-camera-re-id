#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据预处理模块单元测试
测试图像变换、归一化、数据增强等功能
"""
import pytest
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import cv2
from unittest.mock import MagicMock

from reid_model import ReIDModel, parse_device_spec, calculate_distance_matrix


@pytest.mark.unit
class TestImageTransforms:
    """测试图像变换功能"""
    
    def test_image_resize(self, sample_image):
        """测试图像 resize 功能"""
        # 原始尺寸
        orig_width, orig_height = sample_image.size
        
        # 测试不同的 resize 尺寸
        target_sizes = [(112, 112), (224, 224), (384, 384)]
        
        for target_size in target_sizes:
            resized = sample_image.resize(target_size, Image.BILINEAR)
            assert resized.size == target_size, f"Resize failed for size {target_size}"
    
    def test_image_to_tensor(self, sample_image):
        """测试图像转换为 tensor"""
        # PIL Image -> numpy array
        img_array = np.array(sample_image)
        assert img_array.shape == (224, 224, 3)
        assert img_array.dtype == np.uint8
        
        # numpy array -> torch tensor
        tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0.0 and tensor.max() <= 1.0
    
    def test_image_normalization(self, sample_image):
        """测试图像归一化"""
        img_array = np.array(sample_image).astype(np.float32) / 255.0
        
        # 标准 ImageNet 归一化参数
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        normalized = (img_array - mean) / std
        
        # 检查归一化后的值范围
        assert normalized.shape == (224, 224, 3)
        assert not np.isnan(normalized).any()
        assert not np.isinf(normalized).any()
    
    def test_batch_preparation(self, sample_images_batch):
        """测试 batch 数据准备"""
        batch_tensors = []
        
        for img in sample_images_batch:
            # 转换为 tensor
            img_array = np.array(img).astype(np.float32) / 255.0
            tensor = torch.from_numpy(img_array).permute(2, 0, 1)
            batch_tensors.append(tensor)
        
        # 堆叠成 batch
        batch = torch.stack(batch_tensors)
        
        assert batch.shape == (4, 3, 224, 224)
        assert batch.dtype == torch.float32
    
    def test_image_format_conversion(self, sample_frame):
        """测试图像格式转换"""
        # BGR (OpenCV) -> RGB
        bgr_frame = sample_frame
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        
        assert rgb_frame.shape == bgr_frame.shape
        assert rgb_frame.dtype == bgr_frame.dtype
        
        # RGB -> PIL Image
        pil_image = Image.fromarray(rgb_frame)
        assert isinstance(pil_image, Image.Image)
        assert pil_image.mode == 'RGB'


@pytest.mark.unit
class TestDataAugmentation:
    """测试数据增强功能"""
    
    def test_random_horizontal_flip(self, sample_image):
        """测试随机水平翻转"""
        img_array = np.array(sample_image)
        flipped = np.fliplr(img_array)
        
        assert flipped.shape == img_array.shape
        # 检查翻转后的第一列是否等于原图的最后一列
        assert np.array_equal(flipped[:, 0], img_array[:, -1])
    
    def test_random_crop(self, sample_image):
        """测试随机裁剪"""
        width, height = sample_image.size
        crop_size = (112, 112)
        
        # 随机裁剪
        left = np.random.randint(0, width - crop_size[0] + 1)
        top = np.random.randint(0, height - crop_size[1] + 1)
        right = left + crop_size[0]
        bottom = top + crop_size[1]
        
        cropped = sample_image.crop((left, top, right, bottom))
        assert cropped.size == crop_size
    
    def test_color_jitter(self, sample_image):
        """测试颜色抖动"""
        img_array = np.array(sample_image).astype(np.float32)
        
        # 亮度调整
        brightness_factor = np.random.uniform(0.8, 1.2)
        adjusted = np.clip(img_array * brightness_factor, 0, 255).astype(np.uint8)
        
        assert adjusted.shape == img_array.shape
        assert adjusted.dtype == np.uint8


@pytest.mark.unit
class TestDetectionsProcessing:
    """测试检测结果处理"""
    
    def test_detections_to_xyxy(self, sample_detections):
        """测试边界框格式转换"""
        # 检查边界框格式 [x1, y1, x2, y2]
        assert sample_detections.shape[1] == 4
        
        for box in sample_detections:
            x1, y1, x2, y2 = box
            assert x1 < x2, f"Invalid box: x1({x1}) >= x2({x2})"
            assert y1 < y2, f"Invalid box: y1({y1}) >= y2({y2})"
            assert x1 >= 0 and y1 >= 0
    
    def test_crop_from_detections(self, sample_frame, sample_detections):
        """测试从检测结果裁剪图像"""
        import supervision as sv
        
        for box in sample_detections:
            x1, y1, x2, y2 = box.astype(int)
            
            # 确保边界框在图像范围内
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(sample_frame.shape[1], x2)
            y2 = min(sample_frame.shape[0], y2)
            
            crop = sample_frame[y1:y2, x1:x2]
            
            assert crop.shape[0] > 0
            assert crop.shape[1] > 0
            assert crop.shape[2] == 3
    
    def test_empty_detections_handling(self, empty_detections):
        """测试空检测结果的处理"""
        assert empty_detections.shape[0] == 0
        assert empty_detections.shape[1] == 4
        
        # 测试对空检测的处理不应抛出异常
        try:
            # 模拟处理逻辑
            if len(empty_detections) == 0:
                features = np.array([])
            assert features.size == 0
        except Exception as e:
            pytest.fail(f"Empty detections handling failed: {e}")


@pytest.mark.unit
class TestInputValidation:
    """测试输入验证"""
    
    def test_invalid_image_shape(self):
        """测试无效图像形状的处理"""
        # 创建无效形状的数组
        invalid_shapes = [
            np.array([1, 2, 3]),  # 1D
            np.random.randn(224, 224),  # 2D (grayscale without channel)
            np.random.randn(224, 224, 5),  # 5 channels
        ]
        
        for invalid in invalid_shapes:
            # 应该能够处理或抛出预期的异常
            try:
                if len(invalid.shape) == 3 and invalid.shape[2] == 3:
                    # 这是有效的
                    pass
                elif len(invalid.shape) == 2:
                    # 可以转换为3通道
                    converted = np.stack([invalid] * 3, axis=-1)
                    assert converted.shape[2] == 3
            except Exception:
                # 预期的异常
                pass
    
    def test_batch_size_limits(self):
        """测试 batch 大小限制"""
        # 测试不同 batch 大小
        batch_sizes = [1, 4, 8, 16, 32]
        
        for batch_size in batch_sizes:
            dummy_batch = torch.randn(batch_size, 3, 224, 224)
            assert dummy_batch.shape[0] == batch_size
    
    def test_value_range_validation(self):
        """测试数值范围验证"""
        # 测试像素值范围
        valid_pixels = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        assert valid_pixels.min() >= 0
        assert valid_pixels.max() <= 255
        
        # 测试归一化后的范围
        normalized = valid_pixels.astype(np.float32) / 255.0
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0


@pytest.mark.unit
class TestDeviceHandling:
    """测试设备处理"""
    
    def test_parse_device_spec(self):
        """测试设备规格解析"""
        # 测试各种设备规格
        test_cases = [
            ("auto", torch.device),
            ("cpu", torch.device),
        ]
        
        # 如果有 CUDA，添加 CUDA 测试
        if torch.cuda.is_available():
            test_cases.extend([
                ("cuda", torch.device),
                ("cuda:0", torch.device),
            ])
        
        # 如果有 MPS，添加 MPS 测试
        if torch.backends.mps.is_available():
            test_cases.append(("mps", torch.device))
        
        for spec, expected_type in test_cases:
            device = parse_device_spec(spec)
            assert isinstance(device, expected_type)
    
    def test_tensor_device_transfer(self):
        """测试 tensor 设备转移"""
        tensor = torch.randn(3, 224, 224)
        
        # 测试转移到 CPU
        cpu_tensor = tensor.cpu()
        assert cpu_tensor.device.type == 'cpu'
        
        # 测试转移到指定设备
        device = parse_device_spec("cpu")
        device_tensor = tensor.to(device)
        assert str(device_tensor.device) == str(device)


@pytest.mark.unit
class TestEdgeCases:
    """测试边界情况"""
    
    def test_very_small_image(self):
        """测试极小图像"""
        small_img = np.random.randint(0, 256, (16, 16, 3), dtype=np.uint8)
        pil_img = Image.fromarray(small_img)
        
        # 应该能够 resize 到目标尺寸
        resized = pil_img.resize((224, 224), Image.BILINEAR)
        assert resized.size == (224, 224)
    
    def test_very_large_image(self):
        """测试极大图像"""
        large_img = np.random.randint(0, 256, (2000, 2000, 3), dtype=np.uint8)
        pil_img = Image.fromarray(large_img)
        
        # 应该能够 resize 到目标尺寸
        resized = pil_img.resize((224, 224), Image.BILINEAR)
        assert resized.size == (224, 224)
    
    def test_single_channel_image(self):
        """测试单通道图像处理"""
        gray_img = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
        
        # 转换为3通道
        rgb_img = np.stack([gray_img] * 3, axis=-1)
        assert rgb_img.shape == (224, 224, 3)
        
        pil_img = Image.fromarray(rgb_img)
        assert pil_img.mode == 'RGB'


@pytest.mark.unit
class TestEmptyBatchHandling:
    """测试空 batch 场景"""
    
    def test_empty_batch_forward_pass(self, device):
        """测试空 batch 的前向传播"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 空 batch 输入 (0, 3, 224, 224)
        empty_batch = torch.randn(0, 3, 224, 224).to(device)
        
        # 应该能够处理而不崩溃
        with torch.no_grad():
            output = model.backbone_model(empty_batch)
        
        # 验证输出形状
        assert output.shape[0] == 0
        assert output.shape[1] == 128
    
    def test_empty_batch_feature_extraction(self, device):
        """测试空 batch 的特征提取"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 256)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 创建空检测
        mock_detections = MagicMock()
        mock_detections.xyxy = np.array([]).reshape(0, 4)
        mock_detections.__len__ = lambda self: 0
        
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # 应该返回空数组
        features = model.extract_features(mock_detections, frame)
        
        assert isinstance(features, np.ndarray)
        assert features.size == 0
    
    def test_empty_batch_distance_matrix(self):
        """测试空 batch 的距离矩阵计算"""
        # 空 features1
        empty_features1 = np.array([]).reshape(0, 128).astype(np.float32)
        features2 = np.random.randn(5, 128).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(empty_features1, features2)
        assert distance_matrix.shape == (0, 5)
        
        # 空 features2
        features1 = np.random.randn(3, 128).astype(np.float32)
        empty_features2 = np.array([]).reshape(0, 128).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(features1, empty_features2)
        assert distance_matrix.shape == (3, 0)
        
        # 两者都为空
        distance_matrix = calculate_distance_matrix(empty_features1, empty_features2)
        assert distance_matrix.shape == (0, 0)
    
    def test_empty_batch_training_step(self, device):
        """测试空 batch 的训练步骤"""
        import torch.nn as nn
        import torch.optim as optim
        
        model = nn.Linear(128, 10).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        
        # 空 batch
        empty_inputs = torch.randn(0, 128).to(device)
        empty_labels = torch.tensor([], dtype=torch.long).to(device)
        
        # 应该能够处理而不崩溃
        optimizer.zero_grad()
        outputs = model(empty_inputs)
        
        # 空 batch 的输出应该是空 tensor
        assert outputs.shape[0] == 0
        assert outputs.shape[1] == 10
    
    def test_empty_tensor_operations(self):
        """测试空 tensor 的各种操作"""
        # 空 tensor 的堆叠
        empty_list = []
        
        # 尝试堆叠空列表应该抛出错误
        with pytest.raises(RuntimeError):
            torch.stack(empty_list)
        
        # 空 tensor 的 cat 操作
        empty_tensor = torch.randn(0, 128)
        result = torch.cat([empty_tensor, empty_tensor], dim=0)
        assert result.shape[0] == 0


@pytest.mark.unit
class TestMissingLabelHandling:
    """测试标签缺失场景"""
    
    def test_missing_labels_in_dataset(self, tmp_path):
        """测试数据集中标签缺失的处理"""
        # 创建包含缺失标签的 CSV 文件
        csv_path = tmp_path / "partial_labels.csv"
        with open(csv_path, 'w') as f:
            f.write("filename,person_id\n")
            f.write("img1.jpg,0\n")
            f.write("img2.jpg,\n")  # 缺失标签
            f.write("img3.jpg,1\n")
            f.write("img4.jpg,\n")  # 缺失标签
        
        # 读取并处理
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        # 检查缺失值
        assert df['person_id'].isna().sum() == 2
        
        # 过滤掉缺失标签的数据
        df_valid = df.dropna(subset=['person_id'])
        assert len(df_valid) == 2
    
    def test_none_label_handling(self):
        """测试 None 标签的处理"""
        labels = [0, None, 1, None, 2]
        
        # 过滤 None 标签
        valid_labels = [l for l in labels if l is not None]
        assert len(valid_labels) == 3
        assert valid_labels == [0, 1, 2]
    
    def test_negative_label_handling(self):
        """测试负标签的处理（通常表示忽略）"""
        labels = torch.tensor([0, 1, -1, 2, -1, 3])
        
        # 负标签通常用于表示忽略该样本
        valid_mask = labels >= 0
        valid_labels = labels[valid_mask]
        
        assert len(valid_labels) == 4
        assert torch.all(valid_labels >= 0)
    
    def test_inconsistent_label_shape(self):
        """测试标签形状不一致的处理"""
        batch_size = 4
        num_classes = 10
        
        # 正确的标签形状
        logits = torch.randn(batch_size, num_classes)
        correct_labels = torch.randint(0, num_classes, (batch_size,))
        
        # 错误的标签形状（batch 不匹配）
        wrong_labels = torch.randint(0, num_classes, (batch_size + 2,))
        
        # 应该抛出错误 (ValueError 或 RuntimeError)
        with pytest.raises((RuntimeError, ValueError)):
            torch.nn.functional.cross_entropy(logits, wrong_labels)
    
    def test_label_out_of_range(self):
        """测试超出范围的标签"""
        batch_size = 4
        num_classes = 5
        
        logits = torch.randn(batch_size, num_classes)
        
        # 超出范围的标签
        out_of_range_labels = torch.tensor([0, 1, 5, 10])  # 5 和 10 超出范围
        
        # 应该抛出错误 (IndexError 或 RuntimeError)
        with pytest.raises((RuntimeError, IndexError)):
            torch.nn.functional.cross_entropy(logits, out_of_range_labels)
    
    def test_empty_label_list(self):
        """测试空标签列表"""
        empty_labels = []
        
        # 空列表可以转换为 tensor（结果是空 tensor）
        tensor = torch.tensor(empty_labels, dtype=torch.long)
        assert len(tensor) == 0
        
        # 空 numpy 数组也可以转换
        empty_array = np.array([], dtype=np.int64)
        tensor2 = torch.from_numpy(empty_array)
        assert len(tensor2) == 0
