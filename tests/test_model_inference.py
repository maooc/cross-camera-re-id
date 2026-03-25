#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型前向推理单元测试
测试模型加载、前向传播、特征提取等功能
"""
import pytest
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from unittest.mock import Mock, patch, MagicMock

from reid_model import ReIDModel, parse_device_spec


@pytest.mark.unit
class TestModelInitialization:
    """测试模型初始化"""
    
    def test_reid_model_creation(self, device):
        """测试 ReIDModel 基本创建"""
        # 创建一个简单的 mock backbone
        mock_backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(
            backbone_model=mock_backbone,
            device=str(device)
        )
        
        assert model is not None
        assert model.device == device
        assert model.backbone_model is not None
    
    def test_model_from_timm_mock(self, device):
        """测试从 timm 加载模型（使用 mock）"""
        with patch('reid_model.timm.create_model') as mock_create:
            # 设置 mock 返回值 - 需要包含 pretrained_cfg 属性
            mock_model = MagicMock()
            mock_model.pretrained_cfg = {'input_size': (3, 224, 224)}
            mock_model.return_value = torch.randn(1, 512)
            mock_create.return_value = mock_model
            
            with patch('reid_model.timm.list_models') as mock_list:
                mock_list.return_value = ['resnet18']
                
                with patch('reid_model.resolve_data_config') as mock_config:
                    mock_config.return_value = {'input_size': (3, 224, 224)}
                    
                    with patch('reid_model.create_transform') as mock_transform:
                        mock_transform.return_value = lambda x: x
                        
                        model = ReIDModel.from_timm(
                            model_name_or_checkpoint_path='resnet18',
                            device=str(device)
                        )
                        
                        assert model is not None
                        mock_create.assert_called_once()
    
    def test_model_device_placement(self, device):
        """测试模型设备放置"""
        mock_backbone = nn.Linear(10, 10)
        
        model = ReIDModel(
            backbone_model=mock_backbone,
            device=str(device)
        )
        
        # 检查模型参数是否在正确的设备上
        for param in model.backbone_model.parameters():
            assert param.device.type == device.type


@pytest.mark.unit
class TestModelForwardPass:
    """测试模型前向传播"""
    
    def test_forward_single_image(self, device):
        """测试单张图片前向传播"""
        # 创建简单的 backbone
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 创建输入 tensor
        input_tensor = torch.randn(1, 3, 224, 224).to(device)
        
        # 前向传播
        with torch.no_grad():
            output = model.backbone_model(input_tensor)
        
        # 验证输出形状
        assert output.shape[0] == 1  # batch size
        assert output.shape[1] == 128  # feature dimension
    
    def test_forward_batch(self, device):
        """测试 batch 前向传播"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 256)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 测试不同 batch size
        batch_sizes = [1, 4, 8]
        
        for batch_size in batch_sizes:
            input_tensor = torch.randn(batch_size, 3, 224, 224).to(device)
            
            with torch.no_grad():
                output = model.backbone_model(input_tensor)
            
            assert output.shape[0] == batch_size
            assert output.shape[1] == 256
    
    def test_forward_different_input_sizes(self, device):
        """测试不同输入尺寸"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # 自适应池化允许不同输入尺寸
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 测试不同输入尺寸
        input_sizes = [(112, 112), (224, 224), (384, 384)]
        
        for size in input_sizes:
            input_tensor = torch.randn(1, 3, size[0], size[1]).to(device)
            
            with torch.no_grad():
                output = model.backbone_model(input_tensor)
            
            assert output.shape == (1, 128), f"Failed for size {size}"


@pytest.mark.unit
class TestFeatureExtraction:
    """测试特征提取功能"""
    
    def test_extract_features_shape(self, sample_detections, sample_frame, device):
        """测试特征提取输出形状"""
        # 创建 mock ReIDModel
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 512)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # Mock inference_transforms 以避免复杂的图像预处理
        model.inference_transforms = lambda x: torch.randn(3, 224, 224)
        
        # 创建 mock Detections
        mock_detections = MagicMock()
        mock_detections.xyxy = sample_detections
        mock_detections.__len__ = lambda self: len(sample_detections)
        
        # 提取特征
        features = model.extract_features(mock_detections, sample_frame)
        
        # 验证输出
        assert isinstance(features, np.ndarray)
        assert features.shape[0] == len(sample_detections)
        assert features.shape[1] == 512
    
    def test_extract_features_empty_detections(self, device):
        """测试空检测的特征提取"""
        backbone = nn.Linear(10, 10)
        model = ReIDModel(backbone, device=str(device))
        
        # 创建空检测
        mock_detections = MagicMock()
        mock_detections.xyxy = np.array([]).reshape(0, 4)
        mock_detections.__len__ = lambda self: 0
        
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        features = model.extract_features(mock_detections, frame)
        
        assert isinstance(features, np.ndarray)
        assert features.size == 0
    
    def test_feature_normalization(self, device):
        """测试特征归一化"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 生成多个特征并检查是否可比较
        features_list = []
        for _ in range(5):
            input_tensor = torch.randn(1, 3, 224, 224).to(device)
            with torch.no_grad():
                feat = model.backbone_model(input_tensor)
            features_list.append(feat.cpu().numpy().flatten())
        
        features_array = np.array(features_list)
        
        # 检查特征没有 NaN 或 Inf
        assert not np.isnan(features_array).any()
        assert not np.isinf(features_array).any()


@pytest.mark.unit
class TestModelCheckpoint:
    """测试模型检查点功能"""
    
    def test_save_load_checkpoint(self, tmp_path, device):
        """测试保存和加载检查点"""
        from reid_model import save_file, load_safetensors_checkpoint
        import json
        
        # 创建简单的状态字典
        state_dict = {
            'layer1.weight': torch.randn(64, 3, 3, 3),
            'layer1.bias': torch.randn(64),
            'layer2.weight': torch.randn(128, 64),
            'layer2.bias': torch.randn(128),
        }
        
        config = {
            'model_metadata': {
                'model_name_or_checkpoint_path': 'test_model',
                'get_pooled_features': True,
                'kwargs': {}
            },
            'projection_dimension': None
        }
        
        # 保存检查点
        checkpoint_path = tmp_path / "test_checkpoint.safetensors"
        
        # 使用 safetensors 保存
        save_file(state_dict, str(checkpoint_path), metadata={"config": json.dumps(config)})
        
        # 加载检查点
        loaded_state_dict, loaded_config = load_safetensors_checkpoint(
            str(checkpoint_path),
            device="cpu"
        )
        
        # 验证
        assert set(loaded_state_dict.keys()) == set(state_dict.keys())
        assert loaded_config['model_metadata']['model_name_or_checkpoint_path'] == 'test_model'
    
    def test_checkpoint_metadata(self, tmp_path):
        """测试检查点元数据"""
        from reid_model import save_file, safe_open
        import json
        
        metadata = {
            'model_name': 'test_model',
            'version': '1.0',
            'description': 'Test checkpoint'
        }
        
        state_dict = {'weight': torch.randn(10, 10)}
        checkpoint_path = tmp_path / "test_metadata.safetensors"
        
        save_file(state_dict, str(checkpoint_path), metadata={'info': json.dumps(metadata)})
        
        # 读取元数据
        with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
            loaded_metadata = f.metadata()
        
        assert 'info' in loaded_metadata


@pytest.mark.unit
class TestModelInferenceModes:
    """测试模型推理模式"""
    
    def test_eval_mode(self, device):
        """测试评估模式"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.Dropout(0.5),  # Dropout 在 eval 模式下应该被禁用
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 检查模型是否在 eval 模式
        assert not model.backbone_model.training
        
        # 多次前向传播应该得到相同结果
        input_tensor = torch.randn(1, 3, 224, 224).to(device)
        
        with torch.no_grad():
            output1 = model.backbone_model(input_tensor)
            output2 = model.backbone_model(input_tensor)
        
        assert torch.allclose(output1, output2, atol=1e-6)
    
    def test_no_gradient_computation(self, device):
        """测试无梯度计算"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        input_tensor = torch.randn(1, 3, 224, 224).to(device)
        
        # 使用 torch.inference_mode
        with torch.inference_mode():
            output = model.backbone_model(input_tensor)
        
        # 输出不应该有梯度
        assert not output.requires_grad


@pytest.mark.unit
class TestModelErrorHandling:
    """测试模型错误处理"""
    
    def test_invalid_model_name(self):
        """测试无效模型名称"""
        with pytest.raises((ValueError, RuntimeError)):
            # 尝试加载不存在的模型
            with patch('reid_model.timm.list_models') as mock_list:
                mock_list.return_value = []
                ReIDModel.from_timm('nonexistent_model')
    
    def test_invalid_device_spec(self):
        """测试无效设备规格"""
        with pytest.raises(ValueError):
            parse_device_spec('invalid_device')
        
        with pytest.raises(ValueError):
            parse_device_spec('cuda:999')  # 不存在的 GPU
    
    def test_mismatched_input_dimensions(self, device):
        """测试不匹配的输入维度"""
        backbone = nn.Linear(100, 10)
        model = ReIDModel(backbone, device=str(device))
        
        # 输入维度不匹配应该抛出错误
        wrong_input = torch.randn(1, 50).to(device)  # 期望 100，实际 50
        
        with pytest.raises(RuntimeError):
            model.backbone_model(wrong_input)


@pytest.mark.unit
class TestProjectionLayer:
    """测试投影层"""
    
    def test_add_projection_layer(self, device):
        """测试添加投影层"""
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 512)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 添加投影层
        projection_dim = 128
        model._add_projection_layer(projection_dimension=projection_dim)
        
        # 测试前向传播
        input_tensor = torch.randn(1, 3, 224, 224).to(device)
        
        with torch.no_grad():
            output = model.backbone_model(input_tensor)
        
        assert output.shape[1] == projection_dim
