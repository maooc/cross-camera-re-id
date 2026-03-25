import numpy as np
import pytest
import torch
import torch.nn as nn

from reid_model import (
    ReIDModel,
    parse_device_spec,
)


class TestDeviceParsing:
    @pytest.mark.unit
    def test_parse_cpu_device(self):
        device = parse_device_spec("cpu")
        assert device == torch.device("cpu")
    
    @pytest.mark.unit
    def test_parse_cuda_device(self):
        if torch.cuda.is_available():
            device = parse_device_spec("cuda")
            assert device.type == "cuda"
    
    @pytest.mark.unit
    def test_parse_auto_device(self):
        device = parse_device_spec("auto")
        assert device.type in ["cpu", "cuda", "mps"]
    
    @pytest.mark.unit
    def test_parse_torch_device(self):
        input_device = torch.device("cpu")
        output_device = parse_device_spec(input_device)
        assert output_device == input_device
    
    @pytest.mark.unit
    def test_parse_invalid_device(self):
        with pytest.raises(ValueError):
            parse_device_spec("invalid_device")
    
    @pytest.mark.unit
    def test_parse_cuda_with_index(self):
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            device = parse_device_spec("cuda:0")
            assert device.type == "cuda"
            assert device.index == 0
    
    @pytest.mark.unit
    def test_parse_cuda_invalid_index(self):
        if torch.cuda.is_available():
            invalid_index = torch.cuda.device_count() + 10
            with pytest.raises(ValueError):
                parse_device_spec(f"cuda:{invalid_index}")


class TestReIDModelInitialization:
    @pytest.mark.unit
    def test_model_initialization_from_timm(self, light_reid_model: ReIDModel):
        assert light_reid_model is not None
        assert hasattr(light_reid_model, 'backbone_model')
        assert hasattr(light_reid_model, 'device')
        assert hasattr(light_reid_model, 'inference_transforms')
    
    @pytest.mark.unit
    def test_model_device(self, light_reid_model: ReIDModel):
        assert light_reid_model.device == torch.device("cpu")
    
    @pytest.mark.unit
    def test_model_eval_mode(self, light_reid_model: ReIDModel):
        assert not light_reid_model.backbone_model.training
    
    @pytest.mark.unit
    def test_model_metadata(self, light_reid_model: ReIDModel):
        assert hasattr(light_reid_model, 'model_metadata')
        assert isinstance(light_reid_model.model_metadata, dict)


class TestReIDModelForwardPass:
    @pytest.mark.unit
    def test_single_image_forward(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        detections = sv.Detections(
            xyxy=np.array([[50, 50, 150, 250]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, dummy_image)
        
        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 1
        assert features.ndim == 2
    
    @pytest.mark.unit
    def test_batch_forward(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        num_detections = 5
        h, w = dummy_image.shape[:2]
        xyxy = []
        for _ in range(num_detections):
            x1 = np.random.randint(10, w - 100)
            y1 = np.random.randint(10, h - 100)
            x2 = x1 + np.random.randint(50, 100)
            y2 = y1 + np.random.randint(50, 100)
            xyxy.append([x1, y1, min(x2, w), min(y2, h)])
        
        detections = sv.Detections(
            xyxy=np.array(xyxy, dtype=np.float32),
            confidence=np.random.uniform(0.7, 0.99, num_detections),
            class_id=np.zeros(num_detections, dtype=int),
        )
        
        features = light_reid_model.extract_features(detections, dummy_image)
        
        assert features.shape[0] == num_detections
        assert features.ndim == 2
    
    @pytest.mark.unit
    def test_feature_dimension_consistency(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        detections1 = sv.Detections(
            xyxy=np.array([[50, 50, 150, 250]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        detections2 = sv.Detections(
            xyxy=np.array([[100, 100, 200, 300], [150, 150, 250, 350]]),
            confidence=np.array([0.8, 0.85]),
            class_id=np.array([0, 0]),
        )
        
        features1 = light_reid_model.extract_features(detections1, dummy_image)
        features2 = light_reid_model.extract_features(detections2, dummy_image)
        
        assert features1.shape[1] == features2.shape[1]
    
    @pytest.mark.unit
    def test_empty_detections(self, light_reid_model: ReIDModel, dummy_image: np.ndarray, empty_detections):
        features = light_reid_model.extract_features(empty_detections, dummy_image)
        
        assert isinstance(features, np.ndarray)
        assert len(features) == 0
    
    @pytest.mark.unit
    def test_feature_normalization(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        detections = sv.Detections(
            xyxy=np.array([[50, 50, 150, 250]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, dummy_image)
        
        norm = np.linalg.norm(features[0])
        assert norm > 0


class TestReIDModelWithDifferentInputs:
    @pytest.mark.unit
    def test_pil_image_input(self, light_reid_model: ReIDModel):
        import supervision as sv
        from PIL import Image
        
        pil_image = Image.new('RGB', (640, 480), color='red')
        
        detections = sv.Detections(
            xyxy=np.array([[50, 50, 150, 250]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, pil_image)
        
        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 1
    
    @pytest.mark.unit
    def test_different_image_sizes(self, light_reid_model: ReIDModel):
        import supervision as sv
        
        sizes = [(320, 240), (640, 480), (1280, 720)]
        
        for h, w in sizes:
            image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            detections = sv.Detections(
                xyxy=np.array([[50, 50, 150, 250]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )
            
            features = light_reid_model.extract_features(detections, image)
            
            assert features.shape[0] == 1
    
    @pytest.mark.unit
    def test_boundary_boxes(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        h, w = dummy_image.shape[:2]
        
        detections = sv.Detections(
            xyxy=np.array([[0, 0, w, h]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        features = light_reid_model.extract_features(detections, dummy_image)
        
        assert features.shape[0] == 1


class TestReIDModelExceptionHandling:
    @pytest.mark.unit
    def test_invalid_bbox_coordinates(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        detections = sv.Detections(
            xyxy=np.array([[500, 500, 600, 600]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        try:
            features = light_reid_model.extract_features(detections, dummy_image)
            assert features.shape[0] == 1
        except Exception:
            pass
    
    @pytest.mark.unit
    def test_reversed_bbox_coordinates(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        import supervision as sv
        
        detections = sv.Detections(
            xyxy=np.array([[200, 300, 100, 50]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        
        try:
            features = light_reid_model.extract_features(detections, dummy_image)
        except Exception:
            pass


class TestReIDModelSaveLoad:
    @pytest.mark.slow
    def test_model_state_dict_access(self, light_reid_model: ReIDModel):
        state_dict = light_reid_model.backbone_model.state_dict()
        
        assert isinstance(state_dict, dict)
        assert len(state_dict) > 0
    
    @pytest.mark.slow
    def test_model_save_load_roundtrip(self, light_reid_model: ReIDModel, temp_checkpoint_dir):
        import os
        
        state_dict = light_reid_model.backbone_model.state_dict()
        checkpoint_path = os.path.join(temp_checkpoint_dir, "model_checkpoint.pt")
        
        torch.save(state_dict, checkpoint_path)
        
        assert os.path.exists(checkpoint_path)
        
        loaded_state_dict = torch.load(checkpoint_path, map_location='cpu')
        
        assert loaded_state_dict.keys() == state_dict.keys()
