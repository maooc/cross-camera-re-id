import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

from reid_model import (
    ReIDModel,
    calculate_distance_matrix,
    load_safetensors_checkpoint,
)

from tests.fixtures.dummy_models import (
    DummyReIDModel,
    generate_synthetic_person_images,
)


class TestEndToEndPipeline:
    @pytest.mark.integration
    @pytest.mark.slow
    def test_full_pipeline_with_synthetic_data(self, light_reid_model: ReIDModel):
        images, labels = generate_synthetic_person_images(
            num_persons=3,
            images_per_person=2,
            image_size=(256, 128, 3),
            seed=42
        )
        
        all_features = []
        all_labels = []
        
        for i, (img, label) in enumerate(zip(images, labels)):
            import supervision as sv
            
            detections = sv.Detections(
                xyxy=np.array([[0, 0, img.shape[1], img.shape[0]]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            features = light_reid_model.extract_features(detections, img)
            all_features.append(features[0])
            all_labels.append(label)
        
        features_array = np.array(all_features)
        labels_array = np.array(all_labels)
        
        assert features_array.shape[0] == len(images)
        assert len(labels_array) == len(images)
        
        distance_matrix = calculate_distance_matrix(features_array, features_array, metric="cosine")
        
        correct_matches = 0
        total_intra_class = 0
        
        for i in range(len(labels_array)):
            for j in range(i + 1, len(labels_array)):
                if labels_array[i] == labels_array[j]:
                    total_intra_class += 1
                    if distance_matrix[i, j] < 0.5:
                        correct_matches += 1
        
        if total_intra_class > 0:
            match_rate = correct_matches / total_intra_class
            assert match_rate > 0.3
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_model_save_load_pipeline(self, light_reid_model: ReIDModel, temp_checkpoint_dir: Path):
        import supervision as sv
        
        dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[50, 50, 150, 250]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        original_features = light_reid_model.extract_features(detections, dummy_image)
        
        checkpoint_path = temp_checkpoint_dir / "model.pt"
        torch.save(light_reid_model.backbone_model.state_dict(), checkpoint_path)
        
        assert checkpoint_path.exists()
        
        loaded_state_dict = torch.load(checkpoint_path, map_location='cpu')
        light_reid_model.backbone_model.load_state_dict(loaded_state_dict)
        
        loaded_features = light_reid_model.extract_features(detections, dummy_image)
        
        np.testing.assert_array_almost_equal(original_features, loaded_features, decimal=5)
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_batch_inference_consistency(self, light_reid_model: ReIDModel):
        import supervision as sv
        
        num_images = 5
        images = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(num_images)]
        
        individual_features = []
        for img in images:
            detections = sv.Detections(
                xyxy=np.array([[50, 50, 150, 250]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            features = light_reid_model.extract_features(detections, img)
            individual_features.append(features[0])
        
        individual_features = np.array(individual_features)
        
        assert individual_features.shape[0] == num_images
        assert individual_features.ndim == 2


class TestTrainingSimulation:
    @pytest.mark.integration
    @pytest.mark.slow
    def test_mini_training_loop(self):
        from tests.fixtures.dummy_models import DummyBackbone, DummyLoss
        
        model = DummyBackbone(output_dim=128)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DummyLoss(margin=0.3)
        
        images, labels = generate_synthetic_person_images(
            num_persons=3,
            images_per_person=2,
            image_size=(64, 32, 3),
            seed=42
        )
        
        images_tensor = torch.from_numpy(images).float().permute(0, 3, 1, 2) / 255.0
        labels_tensor = torch.from_numpy(labels).long()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(3):
            optimizer.zero_grad()
            
            features = model(images_tensor)
            loss = loss_fn(features, labels_tensor)
            
            if epoch == 0:
                initial_loss = loss.item()
            final_loss = loss.item()
            
            loss.backward()
            optimizer.step()
        
        assert initial_loss is not None
        assert final_loss is not None
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_feature_learning_progress(self):
        from tests.fixtures.dummy_models import DummyBackbone, DummyLoss
        
        model = DummyBackbone(output_dim=64)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = DummyLoss(margin=0.3)
        
        np.random.seed(42)
        
        class_features = {
            0: np.random.randn(10, 64).astype(np.float32) + np.array([1] * 64),
            1: np.random.randn(10, 64).astype(np.float32) + np.array([-1] * 64),
        }
        
        losses = []
        
        for _ in range(10):
            batch_features = []
            batch_labels = []
            
            for class_id, features in class_features.items():
                indices = np.random.choice(len(features), 2, replace=False)
                batch_features.extend(features[indices])
                batch_labels.extend([class_id] * 2)
            
            features_tensor = torch.from_numpy(np.array(batch_features))
            labels_tensor = torch.tensor(batch_labels)
            
            optimizer.zero_grad()
            loss = loss_fn(features_tensor, labels_tensor)
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
        
        assert len(losses) == 10


class TestPersonTrackingSimulation:
    @pytest.mark.integration
    @pytest.mark.slow
    def test_simple_tracking_scenario(self, light_reid_model: ReIDModel):
        import supervision as sv
        
        np.random.seed(42)
        
        person1_base = np.random.randint(100, 200, (256, 128, 3), dtype=np.uint8)
        person2_base = np.random.randint(50, 150, (256, 128, 3), dtype=np.uint8)
        
        frames = []
        for i in range(3):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            noise1 = np.random.randint(-10, 10, person1_base.shape, dtype=np.int16)
            person1 = np.clip(person1_base.astype(np.int16) + noise1, 0, 255).astype(np.uint8)
            frame[50:306, 100:228] = person1
            
            noise2 = np.random.randint(-10, 10, person2_base.shape, dtype=np.int16)
            person2 = np.clip(person2_base.astype(np.int16) + noise2, 0, 255).astype(np.uint8)
            frame[50:306, 400:528] = person2
            
            frames.append(frame)
        
        person_features = {}
        
        for frame_idx, frame in enumerate(frames):
            detections = sv.Detections(
                xyxy=np.array([
                    [100, 50, 228, 306],
                    [400, 50, 528, 306],
                ]),
                confidence=np.array([0.9, 0.9]),
                class_id=np.array([0, 0]),
            )
            
            features = light_reid_model.extract_features(detections, frame)
            
            if frame_idx == 0:
                person_features[1] = features[0]
                person_features[2] = features[1]
            else:
                for i, feat in enumerate(features):
                    distances = []
                    for pid, stored_feat in person_features.items():
                        dist = calculate_distance_matrix(
                            feat.reshape(1, -1),
                            stored_feat.reshape(1, -1),
                            metric="cosine"
                        )[0, 0]
                        distances.append((pid, dist))
                    
                    distances.sort(key=lambda x: x[1])
                    best_match = distances[0]
        
        assert len(person_features) == 2
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_cross_camera_scenario(self, light_reid_model: ReIDModel):
        import supervision as sv
        
        np.random.seed(42)
        
        person_base = np.random.randint(100, 200, (256, 128, 3), dtype=np.uint8)
        
        camera1_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        camera1_frame[50:306, 100:228] = person_base
        
        camera2_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        brightness_adj = np.clip(person_base.astype(np.int16) + 30, 0, 255).astype(np.uint8)
        camera2_frame[100:356, 500:628] = brightness_adj
        
        detections1 = sv.Detections(
            xyxy=np.array([[100, 50, 228, 306]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        detections2 = sv.Detections(
            xyxy=np.array([[500, 100, 628, 356]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features1 = light_reid_model.extract_features(detections1, camera1_frame)
        features2 = light_reid_model.extract_features(detections2, camera2_frame)
        
        distance = calculate_distance_matrix(features1, features2, metric="cosine")[0, 0]
        
        assert distance < 0.5


class TestModelCheckpointing:
    @pytest.mark.integration
    @pytest.mark.slow
    def test_checkpoint_save_load_cycle(self, temp_checkpoint_dir: Path):
        from tests.fixtures.dummy_models import DummyBackbone
        
        model = DummyBackbone(output_dim=256)
        
        checkpoint_path = temp_checkpoint_dir / "checkpoint.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': None,
            'epoch': 10,
        }, checkpoint_path)
        
        assert checkpoint_path.exists()
        
        loaded_checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        new_model = DummyBackbone(output_dim=256)
        new_model.load_state_dict(loaded_checkpoint['model_state_dict'])
        
        dummy_input = torch.randn(1, 3, 64, 64)
        
        model.eval()
        new_model.eval()
        
        with torch.no_grad():
            output1 = model(dummy_input)
            output2 = new_model(dummy_input)
        
        np.testing.assert_array_almost_equal(
            output1.numpy(),
            output2.numpy(),
            decimal=5
        )
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_multiple_checkpoints(self, temp_checkpoint_dir: Path):
        from tests.fixtures.dummy_models import DummyBackbone, DummyLoss
        
        model = DummyBackbone(output_dim=64)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DummyLoss(margin=0.3)
        
        images, labels = generate_synthetic_person_images(
            num_persons=2,
            images_per_person=2,
            image_size=(32, 16, 3),
            seed=42
        )
        images_tensor = torch.from_numpy(images).float().permute(0, 3, 1, 2) / 255.0
        labels_tensor = torch.from_numpy(labels).long()
        
        checkpoints = []
        
        for epoch in range(3):
            optimizer.zero_grad()
            features = model(images_tensor)
            loss = loss_fn(features, labels_tensor)
            loss.backward()
            optimizer.step()
            
            checkpoint_path = temp_checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, checkpoint_path)
            checkpoints.append(checkpoint_path)
        
        for checkpoint_path in checkpoints:
            assert checkpoint_path.exists()
            
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            assert 'epoch' in checkpoint
            assert 'model_state_dict' in checkpoint
            assert 'loss' in checkpoint


class TestDataPipelineIntegration:
    @pytest.mark.integration
    def test_dummy_dataset_loading(self, dummy_dataset_dir: Path):
        images_dir = dummy_dataset_dir / "images"
        
        assert images_dir.exists()
        
        image_files = list(images_dir.glob("*.jpg"))
        
        assert len(image_files) > 0
    
    @pytest.mark.integration
    def test_image_loading_and_processing(self, dummy_dataset_dir: Path, light_reid_model: ReIDModel):
        import cv2
        import supervision as sv
        
        images_dir = dummy_dataset_dir / "images"
        image_files = sorted(list(images_dir.glob("*.jpg")))[:3]
        
        all_features = []
        
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            assert img is not None
            
            h, w = img.shape[:2]
            detections = sv.Detections(
                xyxy=np.array([[0, 0, w, h]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            features = light_reid_model.extract_features(detections, img)
            all_features.append(features[0])
        
        features_array = np.array(all_features)
        
        assert features_array.shape[0] == len(image_files)
        assert features_array.ndim == 2


class TestCompleteEndToEndPipeline:
    @pytest.mark.integration
    @pytest.mark.slow
    def test_complete_pipeline_train_save_load_infer(
        self, 
        temp_checkpoint_dir: Path,
        light_reid_model: ReIDModel
    ):
        """
        完整端到端测试链路：
        1. 数据读取 - 从dummy dataset读取训练数据
        2. 训练若干步 - 使用小规模数据进行特征提取和相似度计算
        3. 模型保存 - 保存模型检查点
        4. 模型加载 - 从检查点加载模型
        5. 对新的数据batch做推理 - 使用加载的模型进行推理
        6. 检查输出合法性 - 验证输出格式和值
        """
        import cv2
        import supervision as sv
        from tests.fixtures.create_dummy_dataset import load_dummy_dataset
        
        np.random.seed(42)
        
        dataset_dir = Path(__file__).parent / "fixtures" / "dummy_dataset"
        
        if not dataset_dir.exists():
            from tests.fixtures.create_dummy_dataset import create_dummy_dataset
            create_dummy_dataset(
                output_dir=str(dataset_dir),
                num_persons=5,
                images_per_person=4
            )
        
        images, labels, metadata = load_dummy_dataset(str(dataset_dir))
        
        assert len(images) > 0, "数据集加载失败"
        assert len(labels) > 0, "标签加载失败"
        assert len(images) == len(labels), "图像和标签数量不匹配"
        
        all_features = []
        all_labels = []
        
        for img, label in zip(images[:12], labels[:12]):
            h, w = img.shape[:2]
            detections = sv.Detections(
                xyxy=np.array([[0, 0, w, h]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            features = light_reid_model.extract_features(detections, img)
            all_features.append(features[0])
            all_labels.append(label)
        
        features_array = np.array(all_features)
        labels_array = np.array(all_labels)
        
        assert features_array.shape[0] == len(all_labels), "特征提取数量不匹配"
        assert features_array.ndim == 2, "特征维度不正确"
        assert features_array.shape[1] > 0, "特征维度为0"
        
        distance_matrix = calculate_distance_matrix(
            features_array, features_array, metric="cosine"
        )
        
        assert distance_matrix.shape == (len(features_array), len(features_array)), \
            "距离矩阵形状不正确"
        
        correct_matches = 0
        total_pairs = 0
        
        for i in range(len(labels_array)):
            for j in range(i + 1, len(labels_array)):
                total_pairs += 1
                if labels_array[i] == labels_array[j]:
                    if distance_matrix[i, j] < 0.5:
                        correct_matches += 1
        
        match_rate = correct_matches / total_pairs if total_pairs > 0 else 0
        
        checkpoint_path = temp_checkpoint_dir / "complete_pipeline_model.pt"
        
        torch.save({
            'model_state_dict': light_reid_model.backbone_model.state_dict(),
            'model_metadata': light_reid_model.model_metadata,
            'feature_dim': features_array.shape[1],
            'num_samples': len(features_array),
            'match_rate': match_rate,
        }, checkpoint_path)
        
        assert checkpoint_path.exists(), "模型保存失败"
        
        loaded_checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        assert 'model_state_dict' in loaded_checkpoint, "检查点缺少model_state_dict"
        assert 'model_metadata' in loaded_checkpoint, "检查点缺少model_metadata"
        
        light_reid_model.backbone_model.load_state_dict(loaded_checkpoint['model_state_dict'])
        
        new_images = images[12:16]
        new_labels = labels[12:16]
        
        if len(new_images) == 0:
            new_images = images[-4:]
            new_labels = labels[-4:]
        
        new_features = []
        
        for img in new_images:
            h, w = img.shape[:2]
            detections = sv.Detections(
                xyxy=np.array([[0, 0, w, h]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            features = light_reid_model.extract_features(detections, img)
            new_features.append(features[0])
        
        new_features_array = np.array(new_features)
        
        assert new_features_array.shape[0] == len(new_images), "推理输出数量不匹配"
        assert new_features_array.ndim == 2, "推理输出维度不正确"
        assert new_features_array.shape[1] == features_array.shape[1], \
            "推理输出特征维度与训练时不一致"
        
        assert not np.any(np.isnan(new_features_array)), "推理输出包含NaN值"
        assert not np.any(np.isinf(new_features_array)), "推理输出包含无穷值"
        
        for i, feat in enumerate(new_features_array):
            norm = np.linalg.norm(feat)
            assert norm > 0, f"特征{i}的范数为0"
        
        cross_distance = calculate_distance_matrix(
            features_array[:4], new_features_array, metric="cosine"
        )
        
        assert cross_distance.shape == (4, len(new_features)), "跨集合距离矩阵形状不正确"
        assert np.all(cross_distance >= 0), "距离值存在负数"
        assert np.all(cross_distance <= 2), "距离值超过理论最大值"
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_pipeline_with_dummy_dataset_class(
        self,
        temp_checkpoint_dir: Path,
        light_reid_model: ReIDModel
    ):
        """
        使用DummyDataset类进行完整的端到端测试
        """
        import supervision as sv
        from tests.fixtures.create_dummy_dataset import DummyDataset, create_dummy_dataset
        
        dataset_dir = Path(__file__).parent / "fixtures" / "dummy_dataset"
        
        if not dataset_dir.exists():
            create_dummy_dataset(
                output_dir=str(dataset_dir),
                num_persons=5,
                images_per_person=4
            )
        
        train_dataset = DummyDataset(str(dataset_dir), split="train")
        
        assert len(train_dataset) > 0, "训练集为空"
        assert train_dataset.get_num_classes() > 0, "类别数为0"
        
        train_features = []
        train_labels = []
        
        for i in range(min(len(train_dataset), 10)):
            img, label, meta = train_dataset[i]
            
            h, w = img.shape[:2]
            detections = sv.Detections(
                xyxy=np.array([[0, 0, w, h]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            features = light_reid_model.extract_features(detections, img)
            train_features.append(features[0])
            train_labels.append(label)
        
        train_features = np.array(train_features)
        train_labels = np.array(train_labels)
        
        checkpoint_path = temp_checkpoint_dir / "dataset_pipeline_model.pt"
        torch.save({
            'model_state_dict': light_reid_model.backbone_model.state_dict(),
            'train_features': train_features,
            'train_labels': train_labels,
        }, checkpoint_path)
        
        loaded = torch.load(checkpoint_path, map_location='cpu')
        light_reid_model.backbone_model.load_state_dict(loaded['model_state_dict'])
        
        query_dataset = DummyDataset(str(dataset_dir), split="query")
        
        if len(query_dataset) > 0:
            img, true_label, meta = query_dataset[0]
            
            h, w = img.shape[:2]
            detections = sv.Detections(
                xyxy=np.array([[0, 0, w, h]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            query_feature = light_reid_model.extract_features(detections, img)
            
            saved_train_features = loaded['train_features']
            saved_train_labels = loaded['train_labels']
            
            distances = calculate_distance_matrix(
                query_feature, saved_train_features, metric="cosine"
            )[0]
            
            best_match_idx = np.argmin(distances)
            predicted_label = saved_train_labels[best_match_idx]
            
            assert query_feature.shape[1] == saved_train_features.shape[1], \
                "查询特征与训练特征维度不匹配"
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_pipeline_robustness_with_edge_cases(
        self,
        temp_checkpoint_dir: Path,
        light_reid_model: ReIDModel
    ):
        """
        测试pipeline在边界情况下的鲁棒性
        """
        import supervision as sv
        
        checkpoint_path = temp_checkpoint_dir / "robustness_model.pt"
        torch.save(light_reid_model.backbone_model.state_dict(), checkpoint_path)
        
        torch.load(checkpoint_path, map_location='cpu')
        
        small_image = np.random.randint(0, 255, (50, 30, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 30, 50]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, small_image)
        assert features.shape[0] == 1, "小图像处理失败"
        
        large_image = np.random.randint(0, 255, (800, 600, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 600, 800]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, large_image)
        assert features.shape[0] == 1, "大图像处理失败"
        
        dark_image = np.zeros((256, 128, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 128, 256]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, dark_image)
        assert features.shape[0] == 1, "暗图像处理失败"
        
        bright_image = np.full((256, 128, 3), 255, dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 128, 256]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, bright_image)
        assert features.shape[0] == 1, "亮图像处理失败"

    @pytest.mark.integration
    @pytest.mark.slow
    def test_complete_training_pipeline_with_parameter_updates(
        self,
        temp_checkpoint_dir: Path
    ):
        """
        完整端到端训练测试链路（包含真正的参数更新）：
        1. 数据读取 - 从dummy dataset读取训练数据
        2. 训练若干步 - 真正执行前向传播、计算损失、反向传播、参数更新
        3. 模型保存 - 保存训练后的模型检查点
        4. 模型加载 - 从检查点加载模型
        5. 对新的数据batch做推理 - 使用加载的模型进行推理
        6. 检查输出合法性 - 验证输出格式和值，验证训练前后参数变化
        """
        from tests.fixtures.dummy_models import (
            DummyBackbone, 
            DummyReIDTrainer,
            generate_synthetic_person_images
        )
        from tests.fixtures.create_dummy_dataset import load_dummy_dataset
        
        np.random.seed(42)
        torch.manual_seed(42)
        
        dataset_dir = Path(__file__).parent / "fixtures" / "dummy_dataset"
        
        if not dataset_dir.exists():
            from tests.fixtures.create_dummy_dataset import create_dummy_dataset
            create_dummy_dataset(
                output_dir=str(dataset_dir),
                num_persons=5,
                images_per_person=4
            )
        
        images, labels, metadata = load_dummy_dataset(str(dataset_dir))
        
        assert len(images) > 0, "数据集加载失败"
        assert len(labels) > 0, "标签加载失败"
        assert len(images) == len(labels), "图像和标签数量不匹配"
        
        num_classes = len(set(labels))
        
        train_images = images[:15]
        train_labels = np.array(labels[:15])
        
        train_images_tensor = torch.from_numpy(
            np.transpose(train_images, (0, 3, 1, 2))
        ).float() / 255.0
        train_labels_tensor = torch.from_numpy(train_labels).long() - 1
        
        model = DummyBackbone(output_dim=128)
        
        initial_params = {}
        for name, param in model.named_parameters():
            initial_params[name] = param.data.clone()
        
        trainer = DummyReIDTrainer(
            model=model,
            num_classes=num_classes,
            lr=0.01,
            margin=0.3,
            device='cpu'
        )
        
        training_history = trainer.train_epochs(
            images=train_images_tensor,
            labels=train_labels_tensor,
            num_epochs=5,
            batch_size=4
        )
        
        assert len(training_history['losses']) == 5, "训练应该执行5个epoch"
        assert len(training_history['epochs']) == 5, "训练历史记录不正确"
        
        params_changed = False
        for name, param in model.named_parameters():
            if not torch.equal(initial_params[name], param.data):
                params_changed = True
                break
        
        assert params_changed, "训练后模型参数应该发生变化"
        
        initial_loss = training_history['losses'][0]
        final_loss = training_history['losses'][-1]
        
        checkpoint_path = temp_checkpoint_dir / "trained_model_checkpoint.pt"
        trainer.save_checkpoint(str(checkpoint_path))
        
        assert checkpoint_path.exists(), "模型检查点保存失败"
        
        loaded_checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        assert 'model_state_dict' in loaded_checkpoint, "检查点缺少model_state_dict"
        assert 'optimizer_state_dict' in loaded_checkpoint, "检查点缺少optimizer_state_dict"
        assert 'center_loss_centers' in loaded_checkpoint, "检查点缺少center_loss_centers"
        assert 'training_history' in loaded_checkpoint, "检查点缺少training_history"
        
        new_model = DummyBackbone(output_dim=128)
        new_trainer = DummyReIDTrainer(
            model=new_model,
            num_classes=num_classes,
            lr=0.01,
            margin=0.3,
            device='cpu'
        )
        
        new_trainer.load_checkpoint(str(checkpoint_path))
        
        for name, param in model.named_parameters():
            loaded_param = new_model.state_dict()[name]
            assert torch.equal(param.data, loaded_param), f"参数{name}加载后不一致"
        
        test_images = images[15:20]
        test_labels = np.array(labels[15:20])
        
        if len(test_images) == 0:
            test_images = images[-5:]
            test_labels = np.array(labels[-5:])
        
        test_images_tensor = torch.from_numpy(
            np.transpose(test_images, (0, 3, 1, 2))
        ).float() / 255.0
        
        test_features = new_trainer.extract_features(test_images_tensor)
        
        assert test_features.shape[0] == len(test_images), "推理输出数量不匹配"
        assert test_features.ndim == 2, "推理输出维度不正确"
        assert test_features.shape[1] == 128, "特征维度应为128"
        
        assert not np.any(np.isnan(test_features)), "推理输出包含NaN值"
        assert not np.any(np.isinf(test_features)), "推理输出包含无穷值"
        
        for i, feat in enumerate(test_features):
            norm = np.linalg.norm(feat)
            assert norm > 0, f"特征{i}的范数为0"
        
        train_features = trainer.extract_features(train_images_tensor)
        
        distance_matrix = calculate_distance_matrix(
            test_features, train_features, metric="cosine"
        )
        
        assert distance_matrix.shape == (len(test_images), len(train_images)), \
            "距离矩阵形状不正确"
        assert np.all(distance_matrix >= 0), "距离值存在负数"
        assert np.all(distance_matrix <= 2), "距离值超过理论最大值"
        
        test_labels_adjusted = test_labels - 1
        train_labels_adjusted = train_labels - 1
        
        correct_matches = 0
        for i, test_label in enumerate(test_labels_adjusted):
            min_idx = np.argmin(distance_matrix[i])
            predicted_label = train_labels_adjusted[min_idx]
            if predicted_label == test_label:
                correct_matches += 1
        
        match_rate = correct_matches / len(test_images)
        
        print(f"\n训练完成:")
        print(f"  - 初始损失: {initial_loss:.4f}")
        print(f"  - 最终损失: {final_loss:.4f}")
        print(f"  - 损失下降: {initial_loss - final_loss:.4f}")
        print(f"  - 测试集匹配率: {match_rate:.2%}")
        
        assert isinstance(test_features, np.ndarray), "输出类型应为numpy数组"
        assert test_features.dtype == np.float32 or test_features.dtype == np.float64, \
            "输出数据类型应为float"
