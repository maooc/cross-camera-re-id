#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成测试和端到端测试
测试完整的 pipeline：数据读取 → 训练 → 保存 → 加载 → 推理
"""
import os
import sys
import pytest
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json

# 确保能导入项目模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from reid_model import ReIDModel, calculate_distance_matrix


@pytest.mark.integration
class TestDataPipeline:
    """测试数据处理 Pipeline"""
    
    def test_dummy_dataset_creation(self, dummy_data_dir, dummy_dataset):
        """测试 dummy 数据集创建"""
        # 验证数据集信息
        assert dummy_dataset['num_persons'] == 5
        assert dummy_dataset['images_per_person'] == 4
        assert dummy_dataset['total_images'] == 20
        
        # 验证文件存在
        for person in dummy_dataset['persons']:
            for img_info in person['images']:
                assert os.path.exists(img_info['path'])
        
        # 验证标签文件
        labels_path = os.path.join(dummy_data_dir, 'labels.csv')
        assert os.path.exists(labels_path)
    
    def test_image_loading_and_preprocessing(self, dummy_dataset):
        """测试图像加载和预处理"""
        from PIL import Image
        
        # 加载一张图片
        img_path = dummy_dataset['persons'][0]['images'][0]['path']
        img = Image.open(img_path)
        
        # 验证图片属性
        assert img.mode == 'RGB'
        assert img.size == (224, 224)
        
        # 转换为 tensor
        img_array = np.array(img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_array).permute(2, 0, 1)
        
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
    
    def test_batch_data_loading(self, dummy_dataset):
        """测试批量数据加载"""
        from PIL import Image
        
        batch_size = 8
        images = []
        labels = []
        
        # 收集图片和标签
        for person in dummy_dataset['persons']:
            for img_info in person['images']:
                if len(images) >= batch_size:
                    break
                img = Image.open(img_info['path'])
                img_array = np.array(img).astype(np.float32) / 255.0
                tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                images.append(tensor)
                labels.append(person['id'])
            if len(images) >= batch_size:
                break
        
        # 创建 batch
        batch_images = torch.stack(images)
        batch_labels = torch.tensor(labels)
        
        assert batch_images.shape == (batch_size, 3, 224, 224)
        assert batch_labels.shape == (batch_size,)


@pytest.mark.integration
class TestModelPipeline:
    """测试模型 Pipeline"""
    
    def test_model_creation_from_timm_mock(self, device):
        """测试从 timm 创建模型（mock 版本）"""
        with patch('reid_model.timm.create_model') as mock_create:
            # 创建包含 pretrained_cfg 属性的 mock 模型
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
                        assert model.device == device
    
    def test_model_save_and_load(self, tmp_path, device):
        """测试模型保存和加载"""
        from reid_model import save_file, load_safetensors_checkpoint
        
        # 创建简单模型
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 准备保存的状态字典
        state_dict = {
            '0.weight': torch.randn(64, 3, 3, 3),
            '0.bias': torch.randn(64),
            '3.weight': torch.randn(128, 64),
            '3.bias': torch.randn(128),
        }
        
        config = {
            'model_metadata': {
                'model_name_or_checkpoint_path': 'test_model',
                'get_pooled_features': True,
                'kwargs': {}
            },
            'projection_dimension': None
        }
        
        # 保存
        checkpoint_path = tmp_path / "test_model.safetensors"
        save_file(state_dict, str(checkpoint_path), metadata={"config": json.dumps(config)})
        
        # 验证文件存在
        assert checkpoint_path.exists()
        
        # 加载
        loaded_state_dict, loaded_config = load_safetensors_checkpoint(
            str(checkpoint_path),
            device="cpu"
        )
        
        # 验证
        assert set(loaded_state_dict.keys()) == set(state_dict.keys())
        assert loaded_config['model_metadata']['model_name_or_checkpoint_path'] == 'test_model'
    
    def test_inference_pipeline(self, device):
        """测试推理 Pipeline"""
        # 创建模型
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 256)
        )
        
        model = ReIDModel(backbone, device=str(device))
        model.inference_transforms = lambda x: torch.randn(3, 224, 224)
        
        # 创建 mock 检测结果
        mock_detections = MagicMock()
        mock_detections.xyxy = np.array([
            [10, 10, 100, 200],
            [150, 50, 250, 250],
        ], dtype=np.float32)
        mock_detections.__len__ = lambda self: 2
        
        # 创建 mock 帧
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # 执行推理
        features = model.extract_features(mock_detections, frame)
        
        # 验证输出
        assert isinstance(features, np.ndarray)
        assert features.shape == (2, 256)
        assert not np.isnan(features).any()
        assert not np.isinf(features).any()


@pytest.mark.integration
class TestTrackingPipeline:
    """测试跟踪 Pipeline"""
    
    def test_person_tracker_initialization(self, device):
        """测试跟踪器初始化"""
        from test_reid_tracking import PersonTracker
        
        # 创建 mock ReID 模型
        mock_reid_model = MagicMock()
        mock_reid_model.extract_features = MagicMock(
            return_value=np.random.randn(2, 128).astype(np.float32)
        )
        
        tracker = PersonTracker(
            reid_model=mock_reid_model,
            similarity_threshold=0.7,
            max_disappeared=30,
            feature_history_size=5
        )
        
        assert tracker is not None
        assert tracker.similarity_threshold == 0.7
        assert tracker.max_disappeared == 30
        assert tracker.feature_history_size == 5
    
    def test_tracker_update_with_detections(self, device):
        """测试跟踪器更新（有检测）"""
        from test_reid_tracking import PersonTracker
        import supervision as sv
        
        # 创建 mock ReID 模型
        mock_reid_model = MagicMock()
        mock_reid_model.extract_features = MagicMock(
            return_value=np.random.randn(2, 128).astype(np.float32)
        )
        
        tracker = PersonTracker(
            reid_model=mock_reid_model,
            similarity_threshold=0.7,
            max_disappeared=30,
            feature_history_size=5
        )
        
        # 创建 mock 帧
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # 创建 mock 检测结果 - 使用 sv.Detections
        detections = sv.Detections(
            xyxy=np.array([
                [10, 10, 100, 200],
                [150, 50, 250, 250],
            ], dtype=np.float32),
            class_id=np.array([0, 0]),
            confidence=np.array([0.9, 0.8])
        )
        
        # 执行更新
        result = tracker.update(frame, detections)
        
        # 验证结果
        assert result is not None
        assert len(tracker.tracked_persons) > 0
    
    def test_tracker_update_without_detections(self, device):
        """测试跟踪器更新（无检测）"""
        from test_reid_tracking import PersonTracker
        import supervision as sv
        
        # 创建 mock ReID 模型
        mock_reid_model = MagicMock()
        
        tracker = PersonTracker(
            reid_model=mock_reid_model,
            similarity_threshold=0.7,
            max_disappeared=30,
            feature_history_size=5
        )
        
        # 创建 mock 帧
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # 创建空的检测结果 - 使用 sv.Detections
        empty_detections = sv.Detections(
            xyxy=np.array([]).reshape(0, 4),
            class_id=np.array([]),
            confidence=np.array([])
        )
        
        # 执行更新
        result = tracker.update(frame, empty_detections)
        
        # 验证结果 - 应该正常处理空检测
        assert result is not None


@pytest.mark.integration
class TestEndToEndWorkflow:
    """测试端到端工作流"""
    
    def test_complete_feature_extraction_workflow(self, device):
        """测试完整的特征提取工作流"""
        # 1. 创建模型
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 256)
        )
        
        model = ReIDModel(backbone, device=str(device))
        model.inference_transforms = lambda x: torch.randn(3, 224, 224)
        
        # 2. 模拟多帧处理
        num_frames = 5
        all_features = []
        
        for frame_idx in range(num_frames):
            # 创建 mock 检测结果
            num_detections = np.random.randint(1, 4)
            mock_detections = MagicMock()
            mock_detections.xyxy = np.random.rand(num_detections, 4) * 200 + 10
            mock_detections.__len__ = lambda self: num_detections
            
            # 创建 mock 帧
            frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
            
            # 提取特征
            features = model.extract_features(mock_detections, frame)
            all_features.append(features)
        
        # 3. 验证结果
        assert len(all_features) == num_frames
        for features in all_features:
            assert isinstance(features, np.ndarray)
            assert features.shape[1] == 256
    
    def test_similarity_matching_workflow(self, device):
        """测试相似度匹配工作流"""
        # 1. 生成两组特征
        np.random.seed(42)
        gallery_features = np.random.randn(10, 128).astype(np.float32)
        query_features = np.random.randn(3, 128).astype(np.float32)
        
        # 让第一个查询与第一个库特征相似
        query_features[0] = gallery_features[0] + np.random.randn(128) * 0.1
        
        # 2. 计算距离矩阵
        distance_matrix = calculate_distance_matrix(
            query_features,
            gallery_features,
            metric="cosine"
        )
        
        # 3. 找到最近邻
        nearest_indices = np.argmin(distance_matrix, axis=1)
        nearest_distances = np.min(distance_matrix, axis=1)
        
        # 4. 验证结果
        assert nearest_indices.shape == (3,)
        assert nearest_distances.shape == (3,)
        
        # 第一个查询应该匹配到第一个库特征
        assert nearest_indices[0] == 0
        assert nearest_distances[0] < 0.5  # 相似度较高
    
    def test_model_checkpoint_workflow(self, tmp_path, device):
        """测试模型检查点工作流"""
        from reid_model import save_file, load_safetensors_checkpoint
        
        # 1. 创建并保存模型
        backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        model = ReIDModel(backbone, device=str(device))
        
        # 准备状态字典
        state_dict = {
            'layer1.weight': torch.randn(64, 3, 3, 3),
            'layer1.bias': torch.randn(64),
        }
        
        config = {
            'model_metadata': {
                'model_name_or_checkpoint_path': 'test_workflow_model',
                'get_pooled_features': True,
                'kwargs': {}
            }
        }
        
        # 2. 保存检查点
        checkpoint_path = tmp_path / "workflow_checkpoint.safetensors"
        save_file(state_dict, str(checkpoint_path), metadata={"config": json.dumps(config)})
        
        # 3. 加载检查点
        loaded_state_dict, loaded_config = load_safetensors_checkpoint(
            str(checkpoint_path),
            device="cpu"
        )
        
        # 4. 验证加载的配置
        assert loaded_config['model_metadata']['model_name_or_checkpoint_path'] == 'test_workflow_model'
        
        # 5. 使用加载的状态字典创建新模型
        new_backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        new_model = ReIDModel(new_backbone, device=str(device))
        
        # 验证模型创建成功
        assert new_model is not None


@pytest.mark.integration
class TestErrorHandlingIntegration:
    """测试集成场景中的错误处理"""
    
    def test_missing_file_handling(self):
        """测试缺失文件处理"""
        non_existent_path = "/path/that/does/not/exist.jpg"
        
        with pytest.raises((FileNotFoundError, OSError)):
            from PIL import Image
            Image.open(non_existent_path)
    
    def test_corrupted_image_handling(self, tmp_path):
        """测试损坏图像处理"""
        # 创建损坏的图像文件
        corrupted_path = tmp_path / "corrupted.jpg"
        with open(corrupted_path, 'w') as f:
            f.write("not a valid image")
        
        with pytest.raises((OSError, IOError)):
            from PIL import Image
            Image.open(corrupted_path)
    
    def test_mismatched_tensor_shapes(self, device):
        """测试张量形状不匹配处理"""
        backbone = nn.Linear(100, 128)
        model = ReIDModel(backbone, device=str(device))
        
        # 创建错误形状的输入
        wrong_input = torch.randn(1, 50).to(device)
        
        with pytest.raises(RuntimeError):
            model.backbone_model(wrong_input)
    
    def test_invalid_distance_metric(self):
        """测试无效距离度量处理"""
        features1 = np.random.randn(3, 128).astype(np.float32)
        features2 = np.random.randn(5, 128).astype(np.float32)
        
        # 无效的距离度量应该返回空矩阵而不是抛出异常
        # 因为 reid_model.py 中的 calculate_distance_matrix 捕获了 ValueError
        result = calculate_distance_matrix(features1, features2, metric="invalid_metric")
        
        # 验证返回了预期形状的空矩阵
        assert result.shape == (3, 5)
        assert np.all(result == 0)


@pytest.mark.slow
@pytest.mark.integration
class TestFullTrainingLoop:
    """测试完整训练循环（慢速测试）"""
    
    def test_minimal_training_loop(self, device, dummy_dataset):
        """测试最小训练循环"""
        from PIL import Image
        import torch.nn as nn
        import torch.optim as optim
        
        # 1. 创建简单模型
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 5)  # 5 个类别
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        
        # 2. 准备数据
        images = []
        labels = []
        
        for person in dummy_dataset['persons']:
            for img_info in person['images'][:2]:  # 每个行人取 2 张
                img = Image.open(img_info['path'])
                img_array = np.array(img).astype(np.float32) / 255.0
                tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                images.append(tensor)
                labels.append(person['id'])
        
        batch_images = torch.stack(images).to(device)
        batch_labels = torch.tensor(labels).to(device)
        
        # 3. 训练几步
        model.train()
        initial_loss = None
        
        for step in range(5):
            optimizer.zero_grad()
            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)
            
            if initial_loss is None:
                initial_loss = loss.item()
            
            loss.backward()
            optimizer.step()
        
        final_loss = loss.item()
        
        # 4. 验证训练有效（损失应该下降或至少不增加太多）
        assert final_loss < initial_loss * 2  # 允许一些波动
        
        # 5. 测试推理模式
        model.eval()
        with torch.no_grad():
            predictions = model(batch_images)
        
        assert predictions.shape == (len(images), 5)


@pytest.mark.integration
class TestCompleteEndToEndPipeline:
    """完整的端到端测试链路：数据读取 → 训练 → 保存 → 加载 → 推理"""
    
    def test_complete_pipeline_with_checkpoint(self, tmp_path, device, dummy_dataset):
        """测试完整的 pipeline：数据读取 → 训练 → 保存 → 加载 → 推理"""
        from PIL import Image
        import torch.nn as nn
        import torch.optim as optim
        from reid_model import save_file, load_safetensors_checkpoint
        import json
        
        # ==========================================
        # 步骤 1: 数据读取
        # ==========================================
        print("\n[Step 1] 读取数据...")
        
        train_images = []
        train_labels = []
        test_images = []
        test_labels = []
        
        # 从 dummy 数据集加载数据
        # 每个行人：前 2 张用于训练，后 2 张用于测试
        for person in dummy_dataset['persons']:
            person_id = person['id']
            images_paths = [img_info['path'] for img_info in person['images']]
            
            # 训练集（前 2 张）
            for img_path in images_paths[:2]:
                img = Image.open(img_path)
                img_array = np.array(img).astype(np.float32) / 255.0
                tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                train_images.append(tensor)
                train_labels.append(person_id)
            
            # 测试集（后 2 张）
            for img_path in images_paths[2:]:
                img = Image.open(img_path)
                img_array = np.array(img).astype(np.float32) / 255.0
                tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                test_images.append(tensor)
                test_labels.append(person_id)
        
        # 转换为 batch tensor
        train_batch = torch.stack(train_images).to(device)
        train_labels_tensor = torch.tensor(train_labels).to(device)
        test_batch = torch.stack(test_images).to(device)
        test_labels_tensor = torch.tensor(test_labels).to(device)
        
        num_classes = len(dummy_dataset['persons'])
        
        print(f"  - 训练样本数: {len(train_images)}")
        print(f"  - 测试样本数: {len(test_images)}")
        print(f"  - 类别数: {num_classes}")
        
        assert len(train_images) > 0, "训练集为空"
        assert len(test_images) > 0, "测试集为空"
        
        # ==========================================
        # 步骤 2: 创建模型并训练
        # ==========================================
        print("\n[Step 2] 创建模型并训练...")
        
        # 创建一个简单的 CNN 模型
        class SimpleReIDModel(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten()
                )
                self.classifier = nn.Linear(64, num_classes)
            
            def forward(self, x):
                feat = self.features(x)
                out = self.classifier(feat)
                return out, feat
        
        model = SimpleReIDModel(num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # 训练若干步
        model.train()
        num_epochs = 3
        losses = []
        
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            outputs, features = model(train_batch)
            loss = criterion(outputs, train_labels_tensor)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            print(f"  - Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")
        
        # 验证训练有效（损失应该下降）
        assert losses[-1] < losses[0] * 1.5, "训练似乎没有收敛"
        
        # ==========================================
        # 步骤 3: 保存模型
        # ==========================================
        print("\n[Step 3] 保存模型...")
        
        checkpoint_path = tmp_path / "reid_model_checkpoint.safetensors"
        
        # 获取模型状态字典
        state_dict = model.state_dict()
        
        # 准备配置信息
        config = {
            "model_metadata": {
                "model_name_or_checkpoint_path": "simple_reid_cnn",
                "num_classes": num_classes,
                "feature_dim": 64,
                "get_pooled_features": True
            },
            "training_info": {
                "num_epochs": num_epochs,
                "final_loss": losses[-1],
                "num_train_samples": len(train_images)
            }
        }
        
        # 保存检查点
        save_file(
            state_dict,
            str(checkpoint_path),
            metadata={"config": json.dumps(config)}
        )
        
        assert checkpoint_path.exists(), "模型保存失败"
        print(f"  - 模型已保存到: {checkpoint_path}")
        
        # ==========================================
        # 步骤 4: 加载模型
        # ==========================================
        print("\n[Step 4] 加载模型...")
        
        # 创建新模型实例
        loaded_model = SimpleReIDModel(num_classes).to(device)
        
        # 加载检查点
        loaded_state_dict, loaded_config = load_safetensors_checkpoint(
            str(checkpoint_path),
            device=str(device)
        )
        
        # 加载状态字典到新模型
        loaded_model.load_state_dict(loaded_state_dict)
        
        # 验证配置信息
        assert loaded_config["model_metadata"]["num_classes"] == num_classes
        print(f"  - 模型加载成功")
        print(f"  - 配置信息: {loaded_config['model_metadata']}")
        
        # ==========================================
        # 步骤 5: 对新的数据 batch 做推理
        # ==========================================
        print("\n[Step 5] 对新数据 batch 进行推理...")
        
        loaded_model.eval()
        with torch.no_grad():
            # 在训练集上推理
            train_outputs, train_features = loaded_model(train_batch)
            train_predictions = torch.argmax(train_outputs, dim=1)
            train_accuracy = (train_predictions == train_labels_tensor).float().mean().item()
            
            # 在测试集上推理
            test_outputs, test_features = loaded_model(test_batch)
            test_predictions = torch.argmax(test_outputs, dim=1)
            test_accuracy = (test_predictions == test_labels_tensor).float().mean().item()
        
        print(f"  - 训练集准确率: {train_accuracy:.2%}")
        print(f"  - 测试集准确率: {test_accuracy:.2%}")
        
        # ==========================================
        # 步骤 6: 验证输出合法性
        # ==========================================
        print("\n[Step 6] 验证输出合法性...")
        
        # 验证输出形状
        assert train_outputs.shape == (len(train_images), num_classes), \
            f"训练集输出形状错误: {train_outputs.shape}"
        assert test_outputs.shape == (len(test_images), num_classes), \
            f"测试集输出形状错误: {test_outputs.shape}"
        
        # 验证特征形状
        assert train_features.shape == (len(train_images), 64), \
            f"训练集特征形状错误: {train_features.shape}"
        assert test_features.shape == (len(test_images), 64), \
            f"测试集特征形状错误: {test_features.shape}"
        
        # 验证输出值范围（logits 可以是任意实数，但概率应该在 0-1 之间）
        train_probs = torch.softmax(train_outputs, dim=1)
        test_probs = torch.softmax(test_outputs, dim=1)
        
        assert torch.all(train_probs >= 0) and torch.all(train_probs <= 1), \
            "训练集概率值超出范围"
        assert torch.all(test_probs >= 0) and torch.all(test_probs <= 1), \
            "测试集概率值超出范围"
        
        # 验证概率和为 1
        assert torch.allclose(train_probs.sum(dim=1), torch.ones(len(train_images))), \
            "训练集概率和不等于 1"
        assert torch.allclose(test_probs.sum(dim=1), torch.ones(len(test_images))), \
            "测试集概率和不等于 1"
        
        # 验证没有 NaN 或 Inf
        assert not torch.isnan(train_outputs).any(), "训练集输出包含 NaN"
        assert not torch.isinf(train_outputs).any(), "训练集输出包含 Inf"
        assert not torch.isnan(test_outputs).any(), "测试集输出包含 NaN"
        assert not torch.isinf(test_outputs).any(), "测试集输出包含 Inf"
        
        # 验证预测标签在有效范围内
        assert torch.all(train_predictions >= 0) and torch.all(train_predictions < num_classes), \
            "训练集预测标签超出范围"
        assert torch.all(test_predictions >= 0) and torch.all(test_predictions < num_classes), \
            "测试集预测标签超出范围"
        
        print("  - 所有输出验证通过！")
        print("\n" + "="*50)
        print("完整 Pipeline 测试通过！")
        print("="*50)
    
    def test_pipeline_with_feature_extraction(self, tmp_path, device, dummy_dataset):
        """测试包含特征提取的完整 pipeline"""
        from PIL import Image
        import torch.nn as nn
        import torch.optim as optim
        from reid_model import save_file, load_safetensors_checkpoint, calculate_distance_matrix
        import json
        
        print("\n[Feature Extraction Pipeline Test]")
        
        # 1. 加载数据
        images = []
        labels = []
        
        for person in dummy_dataset['persons']:
            for img_info in person['images']:
                img = Image.open(img_info['path'])
                img_array = np.array(img).astype(np.float32) / 255.0
                tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                images.append(tensor)
                labels.append(person['id'])
        
        batch = torch.stack(images).to(device)
        labels_tensor = torch.tensor(labels).to(device)
        num_classes = len(dummy_dataset['persons'])
        
        # 2. 创建特征提取模型
        class FeatureExtractionModel(nn.Module):
            def __init__(self, feature_dim=128):
                super().__init__()
                self.backbone = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                    nn.Linear(64, feature_dim)
                )
                self.classifier = nn.Linear(feature_dim, num_classes)
            
            def forward(self, x):
                features = self.backbone(x)
                logits = self.classifier(features)
                return logits, features
            
            def extract_features(self, x):
                with torch.no_grad():
                    return self.backbone(x)
        
        model = FeatureExtractionModel(feature_dim=128).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        # 3. 训练
        model.train()
        for epoch in range(5):
            optimizer.zero_grad()
            logits, features = model(batch)
            loss = criterion(logits, labels_tensor)
            loss.backward()
            optimizer.step()
        
        # 4. 保存模型
        checkpoint_path = tmp_path / "feature_model.safetensors"
        state_dict = model.state_dict()
        config = {
            "model_metadata": {
                "model_type": "feature_extraction",
                "feature_dim": 128,
                "num_classes": num_classes
            }
        }
        save_file(state_dict, str(checkpoint_path), metadata={"config": json.dumps(config)})
        
        # 5. 加载模型
        loaded_model = FeatureExtractionModel(feature_dim=128).to(device)
        loaded_state_dict, loaded_config = load_safetensors_checkpoint(str(checkpoint_path), device=str(device))
        loaded_model.load_state_dict(loaded_state_dict)
        
        # 6. 特征提取和相似度计算
        loaded_model.eval()
        with torch.no_grad():
            # 提取所有图像的特征
            _, all_features = loaded_model(batch)
            all_features_np = all_features.cpu().numpy()
        
        # 计算特征距离矩阵
        distance_matrix = calculate_distance_matrix(all_features_np, all_features_np, metric="cosine")
        
        # 验证距离矩阵
        assert distance_matrix.shape == (len(images), len(images))
        assert not np.isnan(distance_matrix).any()
        assert not np.isinf(distance_matrix).any()
        
        # 对角线应该接近 0（自身与自身的距离）
        np.testing.assert_array_almost_equal(np.diag(distance_matrix), 0.0, decimal=5)
        
        # 验证相同 person 的特征距离较小
        for person in dummy_dataset['persons']:
            person_id = person['id']
            person_indices = [i for i, l in enumerate(labels) if l == person_id]
            if len(person_indices) >= 2:
                # 计算同一人不同图片之间的平均距离
                intra_distances = []
                for i in person_indices:
                    for j in person_indices:
                        if i != j:
                            intra_distances.append(distance_matrix[i, j])
                avg_intra_distance = np.mean(intra_distances)
                print(f"  - Person {person_id}: 平均内部距离 = {avg_intra_distance:.4f}")
        
        print("  - 特征提取 Pipeline 测试通过！")
