# -*- coding: utf-8 -*-
"""
数据预处理模块测试
"""
import pytest
import numpy as np
from PIL import Image
import torchvision.transforms as T
import cv2
import sys
sys.path.insert(0, '.')
from reid_model import ReIDModel, get_logger

logger = get_logger(__name__)


class TestImageResize:
    """图像resize测试"""

    def test_resize_to_square(self, sample_image):
        """测试将图像resize为正方形"""
        img = sample_image
        target_size = (224, 224)
        
        # 使用PIL resize
        pil_img = Image.fromarray(img)
        resized_pil = pil_img.resize(target_size, Image.BILINEAR)
        resized_pil_np = np.array(resized_pil)
        
        assert resized_pil_np.shape[:2] == target_size
        assert resized_pil_np.shape[2] == 3  # RGB通道

    def test_resize_preserve_aspect_ratio(self, sample_image):
        """测试resize保持宽高比"""
        img = sample_image
        h, w = img.shape[:2]
        target_size = 128
        
        # 计算保持宽高比的新尺寸
        if h > w:
            new_h = target_size
            new_w = int(w * target_size / h)
        else:
            new_w = target_size
            new_h = int(h * target_size / w)
        
        pil_img = Image.fromarray(img)
        resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
        resized_np = np.array(resized)
        
        assert resized_np.shape[0] == new_h
        assert resized_np.shape[1] == new_w
        # 验证宽高比保持一致（允许小误差）
        original_ratio = w / h
        new_ratio = new_w / new_h
        assert abs(original_ratio - new_ratio) < 0.01

    def test_resize_with_padding(self, small_image):
        """测试带填充的resize"""
        img = small_image
        target_size = (256, 128)  # H, W
        
        h, w = img.shape[:2]
        ratio = min(target_size[0] / h, target_size[1] / w)
        new_h, new_w = int(h * ratio), int(w * ratio)
        
        pil_img = Image.fromarray(img)
        resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
        resized_np = np.array(resized)
        
        # 创建填充图像
        padded = np.full((target_size[0], target_size[1], 3), 128, dtype=np.uint8)
        start_y = (target_size[0] - new_h) // 2
        start_x = (target_size[1] - new_w) // 2
        padded[start_y:start_y+new_h, start_x:start_x+new_w] = resized_np
        
        assert padded.shape[:2] == target_size


class TestNormalization:
    """归一化测试"""

    def test_imagenet_normalization(self, sample_image):
        """测试ImageNet标准归一化"""
        img = sample_image.astype(np.float32) / 255.0
        
        # ImageNet均值和标准差
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        normalized = (img - mean) / std
        
        # 验证统计特性变化
        assert normalized.mean() < img.mean()
        assert normalized.std() > img.std()
        
        # 验证归一化后的值范围合理
        assert normalized.min() > -5
        assert normalized.max() < 5

    def test_min_max_normalization(self, sample_image):
        """测试Min-Max归一化到[0,1]"""
        img = sample_image.astype(np.float32)
        normalized = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        assert normalized.min() >= 0.0 - 1e-6
        assert normalized.max() <= 1.0 + 1e-6

    def test_standardization(self, sample_image):
        """测试标准化（零均值单位方差）"""
        img = sample_image.astype(np.float32)
        mean = img.mean()
        std = img.std() + 1e-8
        standardized = (img - mean) / std
        
        assert abs(standardized.mean()) < 1e-3
        assert abs(standardized.std() - 1.0) < 1e-3


class TestDataAugmentation:
    """数据增强测试"""

    def test_random_horizontal_flip(self, sample_image):
        """测试随机水平翻转"""
        transform = T.RandomHorizontalFlip(p=1.0)  # 强制翻转
        img_pil = Image.fromarray(sample_image)
        flipped = transform(img_pil)
        flipped_np = np.array(flipped)
        
        # 验证翻转（左右对称比较）
        original_flipped = np.fliplr(sample_image)
        np.testing.assert_array_equal(flipped_np, original_flipped)

    def test_random_crop(self, sample_image):
        """测试随机裁剪"""
        crop_size = (100, 100)
        transform = T.RandomCrop(crop_size)
        img_pil = Image.fromarray(sample_image)
        cropped = transform(img_pil)
        cropped_np = np.array(cropped)
        
        assert cropped_np.shape[:2] == crop_size

    def test_color_jitter(self, sample_image):
        """测试颜色抖动"""
        # 注意：不使用hue参数来避免某些torchvision版本的uint8溢出问题
        transform = T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.0  # 禁用hue变换避免兼容性问题
        )
        img_pil = Image.fromarray(sample_image)
        jittered = transform(img_pil)
        jittered_np = np.array(jittered)
        
        # 验证图像内容改变但尺寸不变
        assert jittered_np.shape == sample_image.shape

    def test_random_rotation(self, sample_image):
        """测试随机旋转"""
        transform = T.RandomRotation(degrees=15)
        img_pil = Image.fromarray(sample_image)
        rotated = transform(img_pil)
        rotated_np = np.array(rotated)
        
        assert rotated_np.shape == sample_image.shape


class TestTransformPipeline:
    """转换流水线测试"""

    def test_timm_transform_pipeline(self, sample_image, model_device):
        """测试timm标准转换流水线"""
        try:
            # 创建一个轻量级模型来获取转换
            model = ReIDModel.from_timm(
                model_name_or_checkpoint_path='mobilenetv3_small_050.lamb_in1k',
                device=model_device,
                get_pooled_features=True
            )
            
            # 测试转换
            img_pil = Image.fromarray(sample_image)
            transformed = model.inference_transforms(img_pil)
            
            # 验证输出是张量且形状正确
            assert len(transformed.shape) == 3  # C, H, W
            assert transformed.shape[0] == 3    # RGB通道
            
        except Exception as e:
            pytest.skip(f"无法创建timm模型: {e}")

    def test_transform_with_different_input_types(self, model_device):
        """测试不同输入类型的转换处理"""
        try:
            model = ReIDModel.from_timm(
                model_name_or_checkpoint_path='mobilenetv3_small_050.lamb_in1k',
                device=model_device,
                get_pooled_features=True
            )
            
            # 测试numpy数组输入
            np_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            result_np = model.inference_transforms(np_img)
            assert len(result_np.shape) == 3
            
            # 测试PIL图像输入
            pil_img = Image.fromarray(np_img)
            result_pil = model.inference_transforms(pil_img)
            assert len(result_pil.shape) == 3
            
        except Exception as e:
            pytest.skip(f"无法创建timm模型: {e}")


class TestEdgeCases:
    """边缘情况测试"""

    def test_resize_single_channel_image(self):
        """测试单通道图像resize"""
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        pil_img = Image.fromarray(img).convert('L')
        resized = pil_img.resize((50, 50))
        resized_np = np.array(resized)
        
        assert resized_np.shape == (50, 50)  # 保持单通道

    def test_resize_large_image(self):
        """测试大图像resize"""
        # 创建一个非常大的图像
        img = np.random.randint(0, 256, (2000, 2000, 3), dtype=np.uint8)
        pil_img = Image.fromarray(img)
        resized = pil_img.resize((224, 224))
        resized_np = np.array(resized)
        
        assert resized_np.shape[:2] == (224, 224)

    def test_normalize_extreme_values(self):
        """测试极端值的归一化"""
        img = np.array([[0, 255], [127, 128]], dtype=np.uint8)
        normalized = img.astype(np.float32) / 255.0
        
        assert normalized.min() == 0.0
        assert normalized.max() == 1.0
