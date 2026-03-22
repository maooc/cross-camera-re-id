# -*- coding: utf-8 -*-
"""
跨摄像头行人重识别 (Cross-Camera Person Re-Identification) 模型
整合了日志记录、PyTorch工具函数和ReID模型的完整实现

包含功能：
- 日志记录工具
- PyTorch设备解析和模型检查点加载
- ReID模型特征提取
- 距离矩阵计算
- 批量特征提取优化
- 自动混合精度(AMP)支持(MPS/CPU/CUDA)
- L2特征归一化
- 可选投影层参数化
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import PIL
import supervision as sv
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.spatial.distance import cdist
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from torchvision.transforms import Compose, ToPILImage
from tqdm.auto import tqdm

# 设置模型缓存目录到项目本地
MODELS_CACHE_DIR = os.path.join(os.getcwd(), "models")
os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
os.environ['TORCH_HOME'] = MODELS_CACHE_DIR


# =============================================================================
# 日志记录模块
# =============================================================================

# 基本日志配置，保持最小化以避免副作用
logging.basicConfig(
    stream=sys.stderr, 
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def get_logger(name: Optional[str]) -> logging.Logger:
    """获取指定名称的日志记录器"""
    return logging.getLogger(name)


# =============================================================================
# PyTorch 工具函数模块
# =============================================================================

def parse_device_spec(device_spec: Union[str, torch.device]) -> torch.device:
    """
    将字符串或torch.device转换为有效的torch.device。
    支持的字符串: 'auto', 'cpu', 'cuda', 'cuda:N' (如 'cuda:0'), 或 'mps'。
    
    Args:
        device_spec (Union[str, torch.device]): 设备规格说明。可以是有效的torch.device对象
            或上述描述的字符串之一。

    Returns:
        torch.device: 对应的torch.device对象。

    Raises:
        ValueError: 如果设备规格无法识别或提供的GPU索引超出可用设备范围。
    """
    if isinstance(device_spec, torch.device):
        return device_spec

    device_str = device_spec.lower()
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    elif device_str == "cpu":
        return torch.device("cpu")
    elif device_str == "cuda":
        return torch.device("cuda")
    elif device_str == "mps":
        return torch.device("mps")
    else:
        match = re.match(r"^cuda:(\d+)$", device_str)
        if match:
            index = int(match.group(1))
            if index < 0:
                raise ValueError(f"GPU索引必须为非负数，得到 {index}。")
            if index >= torch.cuda.device_count():
                raise ValueError(
                    f"请求 cuda:{index} 但只有 {torch.cuda.device_count()} "
                    + "个GPU可用。"
                )
            return torch.device(f"cuda:{index}")

        raise ValueError(f"无法识别的设备规格: {device_spec}")


def load_safetensors_checkpoint(
    checkpoint_path: str, device: str = "cpu"
) -> Tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """
    加载safetensors检查点到张量字典和元数据字典中。

    Args:
        checkpoint_path (str): safetensors检查点的路径。
        device (str): 加载检查点的设备。

    Returns:
        Tuple[dict[str, torch.Tensor], dict[str, Any]]: 包含state_dict和config的元组。
    """
    state_dict = {}
    with safe_open(checkpoint_path, framework="pt", device=device) as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)
        metadata = f.metadata()
        config = json.loads(metadata["config"]) if "config" in metadata else {}
    
    model_metadata = config.pop("model_metadata") if "model_metadata" in config else {}
    if "kwargs" in model_metadata:
        kwargs = model_metadata.pop("kwargs")
        model_metadata = {**kwargs, **model_metadata}
    config["model_metadata"] = model_metadata
    return state_dict, config


# =============================================================================
# ReID 模型模块
# =============================================================================

logger = get_logger(__name__)


def _initialize_reid_model_from_timm(
    cls,
    model_name_or_checkpoint_path: str,
    device: Optional[str] = "auto",
    get_pooled_features: bool = True,
    projection_dimension: Optional[int] = None,
    **kwargs,
):
    """从timm初始化ReID模型的内部函数"""
    # 确保使用本地缓存目录
    os.environ['TORCH_HOME'] = MODELS_CACHE_DIR
    
    if model_name_or_checkpoint_path not in timm.list_models(
        filter=model_name_or_checkpoint_path, pretrained=True
    ):
        probable_model_name_list = timm.list_models(
            f"*{model_name_or_checkpoint_path}*", pretrained=True
        )
        if len(probable_model_name_list) == 0:
            raise ValueError(
                f"模型 {model_name_or_checkpoint_path} 在timm中未找到。"
                + "请检查模型名称并重试。"
            )
        logger.warning(
            f"模型 {model_name_or_checkpoint_path} 在timm中未找到。"
            + f"使用 swin_base_patch4_window12_384.ms_in22k 代替。"
        )
        model_name_or_checkpoint_path = 'swin_base_patch4_window12_384.ms_in22k'
    
    if not get_pooled_features:
        kwargs["global_pool"] = ""
    
    # 设置缓存目录并创建模型
    original_torch_home = os.environ.get('TORCH_HOME')
    os.environ['TORCH_HOME'] = MODELS_CACHE_DIR
    
    try:
        model = timm.create_model(
            model_name_or_checkpoint_path, pretrained=True, num_classes=0, **kwargs
        )
    finally:
        # 恢复原始设置
        if original_torch_home:
            os.environ['TORCH_HOME'] = original_torch_home
        else:
            os.environ.pop('TORCH_HOME', None)
    
    config = resolve_data_config(model.pretrained_cfg)
    transforms = create_transform(**config)
    model_metadata = {
        "model_name_or_checkpoint_path": model_name_or_checkpoint_path,
        "get_pooled_features": get_pooled_features,
        "kwargs": kwargs,
    }
    return cls(model, device, transforms, model_metadata, projection_dimension)


def _initialize_reid_model_from_checkpoint(cls, checkpoint_path: str):
    """从检查点初始化ReID模型的内部函数"""
    state_dict, config = load_safetensors_checkpoint(checkpoint_path)
    reid_model_instance = _initialize_reid_model_from_timm(
        cls, **config["model_metadata"]
    )
    if config.get("projection_dimension"):
        reid_model_instance._add_projection_layer(
            projection_dimension=config["projection_dimension"]
        )
    for k, v in state_dict.items():
        state_dict[k] = state_dict[k].to(reid_model_instance.device)
    reid_model_instance.backbone_model.load_state_dict(state_dict)
    return reid_model_instance


class ReIDModel:
    """
    用于从检测裁剪中提取特征的ReID模型，适用于利用外观特征的跟踪器。

    Args:
        backbone_model (nn.Module): 用作骨干网络的torch模型。
        device (Optional[str]): 运行模型的设备。
        transforms (Optional[Union[Callable, list[Callable]]]): 应用于输入图像的变换。
        model_metadata (dict[str, Any]): 关于模型架构的元数据。
        projection_dimension (Optional[int]): 可选的投影层输出维度，用于降维。
    """

    def __init__(
        self,
        backbone_model: nn.Module,
        device: Optional[str] = "auto",
        transforms: Optional[Union[Callable, list[Callable]]] = None,
        model_metadata: dict[str, Any] = None,
        projection_dimension: Optional[int] = None,
    ):
        if model_metadata is None:
            model_metadata = {}
            
        self.backbone_model = backbone_model
        self.device = parse_device_spec(device or "auto")
        self.backbone_model.to(self.device)
        self.backbone_model.eval()
        
        if transforms is None:
            self.inference_transforms = ToPILImage()
        else:
            self.inference_transforms = Compose(
                [ToPILImage(), *transforms]
                if isinstance(transforms, list)
                else [ToPILImage(), transforms]
            )
        self.model_metadata = model_metadata
        
        # 添加投影层（如果指定）
        if projection_dimension is not None:
            self._add_projection_layer(projection_dimension)
        
        # 记录设备信息
        self._log_device_info()

    @classmethod
    def from_timm(
        cls,
        model_name_or_checkpoint_path: str,
        device: Optional[str] = "auto",
        get_pooled_features: bool = True,
        projection_dimension: Optional[int] = None,
        **kwargs,
    ) -> 'ReIDModel':
        """
        使用timm模型作为骨干网络创建ReIDModel。

        Args:
            model_name_or_checkpoint_path (str): 要使用的timm模型名称或
                safetensors检查点的路径。如果找不到确切的模型名称，
                将使用timm.list_models中最接近的匹配。
            device (str): 运行模型的设备。
            get_pooled_features (bool): 是否从模型获取池化特征。
            projection_dimension (Optional[int]): 可选的投影层输出维度，用于特征降维。
            **kwargs: 传递给timm.create_model的附加关键字参数。

        Returns:
            ReIDModel: ReIDModel的新实例。
        """
        if os.path.exists(model_name_or_checkpoint_path):
            return _initialize_reid_model_from_checkpoint(
                cls, model_name_or_checkpoint_path
            )
        else:
            return _initialize_reid_model_from_timm(
                cls,
                model_name_or_checkpoint_path,
                device,
                get_pooled_features,
                projection_dimension,
                **kwargs,
            )

    def _add_projection_layer(self, projection_dimension: int):
        """添加投影层到模型"""
        # 获取backbone的输出维度
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            backbone_output = self.backbone_model(dummy_input)
            input_dim = backbone_output.shape[-1]
        
        # 创建投影层
        projection_layer = nn.Linear(input_dim, projection_dimension)
        
        # 将投影层添加到模型
        self.backbone_model = nn.Sequential(
            self.backbone_model,
            projection_layer
        ).to(self.device)

    def _log_device_info(self):
        """记录设备和AMP配置信息"""
        device_type = self.device.type
        if device_type == "mps":
            logger.info("Using MPS autocast fp16")
        elif device_type == "cuda":
            logger.info("Using CUDA autocast fp16")
        else:
            logger.info("Falling back to CPU float32")

    def extract_features(
        self, detections: sv.Detections, frame: Union[np.ndarray, PIL.Image.Image]
    ) -> np.ndarray:
        """
        从帧中的检测裁剪提取特征。
        实现了批量处理、自动混合精度(AMP)和L2归一化优化。

        Args:
            detections (sv.Detections): 要提取特征的检测结果。
            frame (np.ndarray or PIL.Image.Image): 输入帧。

        Returns:
            np.ndarray: 每个检测的提取特征，形状为 (N, D)，已进行L2归一化。
        """
        # 处理空检测情况
        if len(detections) == 0:
            # 获取特征维度
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
                dummy_output = self.backbone_model(dummy_input)
                feat_dim = dummy_output.shape[-1]
            return np.zeros((0, feat_dim), dtype=np.float32)

        # 转换PIL图像为numpy数组
        if isinstance(frame, PIL.Image.Image):
            frame = np.array(frame)

        # 收集所有裁剪图像并组成批次
        crop_tensors = []
        for box in detections.xyxy:
            crop = sv.crop_image(image=frame, xyxy=[*box.astype(int)])
            tensor = self.inference_transforms(crop)
            crop_tensors.append(tensor)
        
        # 堆叠为批次张量并移至设备
        batch_tensor = torch.stack(crop_tensors, dim=0).to(self.device)

        # 确定autocast配置
        device_type = self.device.type
        use_autocast = device_type in ["mps", "cuda"]
        autocast_dtype = torch.float16  # MPS不支持bfloat16

        # 批量前向推理
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast(device_type=device_type, dtype=autocast_dtype):
                    features = self.backbone_model(batch_tensor)
            else:
                features = self.backbone_model(batch_tensor)
            
            # L2归一化
            features = F.normalize(features, p=2, dim=1)

        # 转换为numpy数组返回（确保使用float32提高数值稳定性）
        return features.cpu().float().numpy()


# =============================================================================
# 距离计算模块
# =============================================================================

def calculate_distance_matrix(
    features1: np.ndarray,
    features2: np.ndarray,
    metric: str = "cosine"
) -> np.ndarray:
    """
    计算两组特征嵌入之间的成对距离矩阵。

    Args:
        features1 (np.ndarray): 形状为(N, D)的N个特征嵌入数组，每个维度为D。
        features2 (np.ndarray): 形状为(M, D)的M个特征嵌入数组，每个维度为D。
        metric (str): 使用的距离度量。参见scipy.spatial.distance.cdist。
                      默认为"cosine"。

    Returns:
        np.ndarray: 形状为(N, M)的距离矩阵，其中元素(i, j)是
                    features1[i]和features2[j]之间的距离。
                    如果任一特征集为空或维度不匹配导致cdist无法处理，
                    则返回空数组。
    """
    if features1.ndim == 1:
        features1 = features1.reshape(1, -1)
    if features2.ndim == 1:
        features2 = features2.reshape(1, -1)

    if features1.size == 0 or features2.size == 0:
        # 如果其中一个为空，返回适当形状的空数组
        return np.zeros((features1.shape[0], features2.shape[0]))

    # 确保特征为2D以供cdist使用
    if features1.ndim != 2 or features2.ndim != 2:
        logger.error("特征数组必须是2维的才能用于cdist。")
        return np.zeros((features1.shape[0], features2.shape[0]))

    try:
        distance_matrix = cdist(features1, features2, metric=metric)
    except ValueError as e:
        logger.error(f"使用cdist计算距离矩阵时出错: {e}")
        # 当维度不匹配时可能发生这种情况，例如(N,D1)和(M,D2)其中D1!=D2
        # 返回预期输出形状的空矩阵
        return np.zeros((features1.shape[0], features2.shape[0]))

    return distance_matrix


# =============================================================================
# 跟踪器中使用的距离计算函数
# =============================================================================

def _get_appearance_distance_matrix(
    trackers: list,
    detection_features: np.ndarray,
    distance_metric: str = "cosine"
) -> np.ndarray:
    """
    计算跟踪器和检测之间的外观距离矩阵。

    Args:
        trackers: 跟踪器列表，每个跟踪器应有get_feature()方法。
        detection_features (np.ndarray): 从当前检测提取的特征。
        distance_metric (str): 距离度量方法。

    Returns:
        np.ndarray: 外观距离矩阵。
    """
    if len(trackers) == 0 or len(detection_features) == 0:
        return np.zeros((len(trackers), len(detection_features)))

    track_features = np.array([t.get_feature() for t in trackers])
    distance_matrix = cdist(
        track_features, detection_features, metric=distance_metric
    )
    distance_matrix = np.clip(distance_matrix, 0, 1)

    return distance_matrix


def _get_combined_distance_matrix(
    iou_matrix: np.ndarray,
    appearance_dist_matrix: np.ndarray,
    appearance_weight: float = 0.5,
    minimum_iou_threshold: float = 0.1,
    appearance_threshold: float = 0.8
) -> np.ndarray:
    """
    将IOU和外观距离组合成单一距离矩阵。

    Args:
        iou_matrix (np.ndarray): 跟踪器和检测之间的IOU矩阵。
        appearance_dist_matrix (np.ndarray): 外观距离矩阵。
        appearance_weight (float): 外观特征的权重。
        minimum_iou_threshold (float): 最小IOU阈值。
        appearance_threshold (float): 外观距离阈值。

    Returns:
        np.ndarray: 组合距离矩阵。
    """
    iou_distance: np.ndarray = 1 - iou_matrix
    combined_dist = (
        (1 - appearance_weight) * iou_distance 
        + appearance_weight * appearance_dist_matrix
    )

    # 为低于阈值的IOU设置高距离
    mask = iou_matrix < minimum_iou_threshold
    combined_dist[mask] = 1.0

    # 为超过阈值的外观距离设置高距离  
    mask = appearance_dist_matrix > appearance_threshold
    combined_dist[mask] = 1.0

    return combined_dist


# =============================================================================
# 自检功能
# =============================================================================

class _SimpleTestBackbone(nn.Module):
    """用于自检的极简CNN backbone，不依赖任何预训练权重"""
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(32, feature_dim)
    
    def forward(self, x):
        x = self.features(x)
        x = self.fc(x)
        return x


def _create_test_transforms():
    """创建测试用的transforms（与timm行为一致）"""
    from torchvision import transforms
    
    # 模拟timm的默认transforms行为
    return transforms.Compose([
        transforms.Resize(size=224),
        transforms.CenterCrop(size=224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def run_self_test():
    """
    轻量自检功能，完全不依赖权重下载，使用随机张量模拟验证：
    1. 批处理前向在CPU与（可用时）MPS上都能跑通
    2. 归一化后向量L2范数≈1
    3. 投影层后输出维度匹配projection_dimension
    4. 遇到无检测时返回形状(0, D)的空数组而不报错
    """
    logger.info("=" * 60)
    logger.info("开始ReID模型自检（无权重下载模式）...")
    logger.info("=" * 60)
    
    # 测试不同设备
    devices_to_test = ["cpu"]
    if torch.backends.mps.is_available():
        devices_to_test.append("mps")
    if torch.cuda.is_available():
        devices_to_test.append("cuda")
    
    # 固定特征维度用于测试
    base_feature_dim = 256
    test_transforms = _create_test_transforms()
    
    for device in devices_to_test:
        logger.info(f"\n--- 测试设备: {device} ---")
        
        # 1. 测试无投影层模型（直接创建，不通过timm）
        backbone = _SimpleTestBackbone(feature_dim=base_feature_dim)
        model = ReIDModel(
            backbone_model=backbone,
            device=device,
            transforms=test_transforms,
        )
        logger.info(f"✓ 无投影层模型创建成功，设备: {model.device}")
        
        # 验证特征维度
        feat_dim = model.backbone_model(torch.randn(1, 3, 224, 224).to(model.device)).shape[-1]
        assert feat_dim == base_feature_dim, f"特征维度不匹配: {feat_dim} != {base_feature_dim}"
        
        # 测试空检测
        empty_detections = sv.Detections.empty()
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        empty_result = model.extract_features(empty_detections, dummy_frame)
        assert empty_result.shape == (0, base_feature_dim), f"空检测返回形状错误: {empty_result.shape}"
        logger.info("✓ 空检测处理正确")
        
        # 创建模拟检测
        num_detections = 4
        xyxy = np.array([
            [50, 50, 150, 250],
            [200, 50, 300, 250],
            [350, 50, 450, 250],
            [500, 50, 600, 250],
        ], dtype=np.float32)
        detections = sv.Detections(xyxy=xyxy)
        
        # 测试批量特征提取
        features = model.extract_features(detections, dummy_frame)
        assert features.shape == (num_detections, base_feature_dim), f"特征形状错误: {features.shape}"
        logger.info(f"✓ 批量特征提取正确，形状: {features.shape}")
        
        # 验证L2归一化（MPS float16有轻微精度误差，使用较宽松阈值）
        norms = np.linalg.norm(features, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-3)
        logger.info(f"✓ L2归一化验证通过，范数范围: [{norms.min():.6f}, {norms.max():.6f}]")
        
        # 2. 测试带投影层的模型
        proj_dim = 128
        backbone_proj = _SimpleTestBackbone(feature_dim=base_feature_dim)
        model_proj = ReIDModel(
            backbone_model=backbone_proj,
            device=device,
            transforms=test_transforms,
            projection_dimension=proj_dim,
        )
        logger.info(f"✓ 带投影层(维度={proj_dim})的模型创建成功")
        
        # 验证投影维度
        features_proj = model_proj.extract_features(detections, dummy_frame)
        assert features_proj.shape == (num_detections, proj_dim), f"投影特征形状错误: {features_proj.shape}"
        logger.info(f"✓ 投影层输出维度正确: {features_proj.shape}")
        
        # 验证投影后的特征也经过归一化
        norms_proj = np.linalg.norm(features_proj, axis=1)
        np.testing.assert_allclose(norms_proj, 1.0, atol=1e-3)
        logger.info(f"✓ 投影特征L2归一化验证通过")
    
    logger.info("\n" + "=" * 60)
    logger.info("所有自检项目通过! ✓")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_self_test()
