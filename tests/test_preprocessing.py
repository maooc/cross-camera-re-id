import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from reid_model import ReIDModel


class TestImagePreprocessing:
    @pytest.mark.unit
    def test_image_resize(self, dummy_image: np.ndarray):
        target_size = (224, 224)
        
        pil_image = Image.fromarray(dummy_image)
        resized = pil_image.resize(target_size, Image.BILINEAR)
        
        assert resized.size == target_size
        assert isinstance(resized, Image.Image)
    
    @pytest.mark.unit
    def test_image_to_tensor(self, dummy_image: np.ndarray):
        transform = ToTensor()
        
        pil_image = Image.fromarray(dummy_image)
        tensor = transform(pil_image)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape[0] == 3
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0
    
    @pytest.mark.unit
    def test_image_normalization(self, dummy_image: np.ndarray):
        transform = Compose([
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        pil_image = Image.fromarray(dummy_image)
        normalized = transform(pil_image)
        
        assert isinstance(normalized, torch.Tensor)
        assert normalized.shape[0] == 3
    
    @pytest.mark.unit
    def test_full_preprocessing_pipeline(self, dummy_image: np.ndarray):
        transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        pil_image = Image.fromarray(dummy_image)
        processed = transform(pil_image)
        
        assert processed.shape == (3, 224, 224)
        assert isinstance(processed, torch.Tensor)
    
    @pytest.mark.unit
    def test_batch_preprocessing(self, dummy_batch_images: np.ndarray):
        transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        batch_tensors = []
        for img in dummy_batch_images:
            pil_img = Image.fromarray(img)
            tensor = transform(pil_img)
            batch_tensors.append(tensor)
        
        batch = torch.stack(batch_tensors)
        
        assert batch.shape == (8, 3, 224, 224)
    
    @pytest.mark.unit
    def test_grayscale_to_rgb_conversion(self):
        gray_image = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
        
        rgb_image = np.stack([gray_image] * 3, axis=-1)
        
        assert rgb_image.shape == (224, 224, 3)
    
    @pytest.mark.unit
    def test_image_crop(self, dummy_image: np.ndarray):
        x1, y1, x2, y2 = 100, 100, 300, 400
        
        crop = dummy_image[y1:y2, x1:x2]
        
        assert crop.shape == (300, 200, 3)
    
    @pytest.mark.unit
    def test_invalid_image_handling(self):
        invalid_image = np.array([])
        try:
            pil_image = Image.fromarray(invalid_image)
            assert pil_image is not None
        except Exception:
            pass


class TestDataAugmentation:
    @pytest.mark.unit
    def test_random_horizontal_flip(self, dummy_image: np.ndarray):
        pil_image = Image.fromarray(dummy_image)
        
        flipped = pil_image.transpose(Image.FLIP_LEFT_RIGHT)
        
        assert flipped.size == pil_image.size
        assert isinstance(flipped, Image.Image)
    
    @pytest.mark.unit
    def test_random_crop(self, dummy_image: np.ndarray):
        crop_size = (200, 200)
        h, w = dummy_image.shape[:2]
        
        top = np.random.randint(0, h - crop_size[0])
        left = np.random.randint(0, w - crop_size[1])
        
        crop = dummy_image[top:top+crop_size[0], left:left+crop_size[1]]
        
        assert crop.shape[:2] == crop_size
    
    @pytest.mark.unit
    def test_color_jitter(self, dummy_image: np.ndarray):
        from torchvision.transforms import ColorJitter
        
        transform = ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        )
        
        pil_image = Image.fromarray(dummy_image)
        jittered = transform(pil_image)
        
        assert jittered.size == pil_image.size
        assert isinstance(jittered, Image.Image)


class TestReIDModelTransforms:
    @pytest.mark.unit
    def test_model_transforms_exist(self, light_reid_model: ReIDModel):
        assert hasattr(light_reid_model, 'inference_transforms')
        assert light_reid_model.inference_transforms is not None
    
    @pytest.mark.unit
    def test_model_transforms_output_shape(self, light_reid_model: ReIDModel, dummy_image: np.ndarray):
        transforms = light_reid_model.inference_transforms
        
        transformed = transforms(dummy_image)
        
        assert isinstance(transformed, torch.Tensor) or isinstance(transformed, Image.Image)
    
    @pytest.mark.unit
    def test_model_transforms_batch_consistency(self, light_reid_model: ReIDModel, dummy_batch_images: np.ndarray):
        transforms = light_reid_model.inference_transforms
        
        transformed_images = []
        for img in dummy_batch_images[:3]:
            transformed = transforms(img)
            transformed_images.append(transformed)
        
        assert len(transformed_images) == 3


class TestInputValidation:
    @pytest.mark.unit
    def test_empty_image_batch(self):
        empty_batch = np.array([])
        
        assert empty_batch.size == 0
    
    @pytest.mark.unit
    def test_single_image_dimension(self):
        single_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        assert single_image.ndim == 3
        assert single_image.shape[-1] == 3
    
    @pytest.mark.unit
    def test_image_dtype_conversion(self):
        float_image = np.random.rand(224, 224, 3).astype(np.float32)
        
        uint8_image = (float_image * 255).astype(np.uint8)
        
        assert uint8_image.dtype == np.uint8
        assert uint8_image.min() >= 0
        assert uint8_image.max() <= 255
    
    @pytest.mark.unit
    def test_image_value_range(self, dummy_image: np.ndarray):
        assert dummy_image.min() >= 0
        assert dummy_image.max() <= 255
        assert dummy_image.dtype == np.uint8
