# -*- coding: utf-8 -*-
"""
测试数据工具函数
"""
import os
import csv
import numpy as np
from PIL import Image
from typing import List, Tuple, Dict, Optional


def load_label_map(label_map_path: str = "tests/fixtures/label_map.txt") -> Dict[str, int]:
    """
    从标签映射文件加载目录名到人物ID的映射
    
    Args:
        label_map_path: 标签映射文件路径
        
    Returns:
        字典: {目录名: 人物ID}
    """
    label_map = {}
    
    if not os.path.exists(label_map_path):
        return label_map
    
    with open(label_map_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split(',')
            if len(parts) >= 2:
                dir_name = parts[0].strip()
                person_id = int(parts[1].strip())
                label_map[dir_name] = person_id
    
    return label_map


def load_annotations(annotations_path: str = "tests/fixtures/annotations.csv") -> List[Dict]:
    """
    从CSV标注文件加载详细标注信息
    
    Args:
        annotations_path: 标注文件路径
        
    Returns:
        标注字典列表，每个字典包含图像路径、ID、相机ID等信息
    """
    annotations = []
    
    if not os.path.exists(annotations_path):
        return annotations
    
    with open(annotations_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            annotations.append(row)
    
    return annotations


def load_dummy_dataset(data_dir: str, use_label_file: bool = True) -> Tuple[List[np.ndarray], List[int]]:
    """
    加载dummy数据集
    
    Args:
        data_dir: 数据集目录
        use_label_file: 是否使用独立的标签映射文件（True时优先使用label_map.txt）
        
    Returns:
        图像列表和对应的ID标签
    """
    images = []
    labels = []
    
    if not os.path.exists(data_dir):
        return images, labels
    
    # 加载标签映射（优先使用独立标签文件）
    label_map = None
    if use_label_file:
        label_map = load_label_map()
        if label_map:
            print(f"[data_utils] 使用标签映射文件，共 {len(label_map)} 个类别")
    
    for person_dir in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person_dir)
        if not os.path.isdir(person_path) or not person_dir.startswith("person_"):
            continue
        
        # 优先从标签映射文件获取ID，其次从目录名解析
        if label_map and person_dir in label_map:
            person_id = label_map[person_dir]
        else:
            # 从目录名解析作为后备方案
            person_id_str = person_dir.split("_")[1]
            person_id = int(person_id_str)
        
        for img_file in sorted(os.listdir(person_path)):
            if not img_file.endswith((".jpg", ".png", ".jpeg")):
                continue
                
            img_path = os.path.join(person_path, img_file)
            img = Image.open(img_path).convert("RGB")
            images.append(np.array(img))
            labels.append(person_id)
    
    return images, labels


def load_dataset_with_annotations(data_dir: str = "tests/fixtures/data") -> Tuple[List[np.ndarray], List[Dict]]:
    """
    加载带完整标注信息的数据集
    
    Args:
        data_dir: 数据集根目录
        
    Returns:
        图像列表和对应的标注信息列表
    """
    images = []
    annotations_list = []
    
    annotations = load_annotations()
    if not annotations:
        return images, annotations_list
    
    for ann in annotations:
        img_rel_path = ann.get('image_path', '')
        img_path = os.path.join(data_dir, img_rel_path)
        
        if not os.path.exists(img_path):
            continue
            
        img = Image.open(img_path).convert("RGB")
        images.append(np.array(img))
        annotations_list.append(ann)
    
    return images, annotations_list


def load_dummy_dataset_as_batch(data_dir: str, batch_size: int = 4) -> Tuple[List[List[np.ndarray]], List[List[int]]]:
    """
    以batch形式加载dummy数据集
    
    Args:
        data_dir: 数据集目录
        batch_size: 批大小
        
    Returns:
        批次图像列表和对应的ID标签批次
    """
    images, labels = load_dummy_dataset(data_dir)
    
    image_batches = []
    label_batches = []
    
    for i in range(0, len(images), batch_size):
        end_idx = min(i + batch_size, len(images))
        image_batches.append(images[i:end_idx])
        label_batches.append(labels[i:end_idx])
    
    return image_batches, label_batches


def create_synthetic_detections(
    num_detections: int = 5,
    image_size: Tuple[int, int] = (224, 224),
    max_size: int = 100
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    创建合成的检测框
    
    Args:
        num_detections: 检测框数量
        image_size: 图像尺寸 (H, W)
        max_size: 最大框尺寸
        
    Returns:
        带有检测框的图像列表和检测框坐标
    """
    images = []
    boxes = []
    
    h, w = image_size
    
    for _ in range(num_detections):
        # 随机框坐标
        x1 = np.random.randint(0, w - max_size)
        y1 = np.random.randint(0, h - max_size)
        box_w = np.random.randint(30, max_size)
        box_h = np.random.randint(30, max_size)
        x2 = min(x1 + box_w, w)
        y2 = min(y1 + box_h, h)
        
        boxes.append([x1, y1, x2, y2])
        
        # 创建随机图像
        img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        images.append(img)
    
    return images, np.array(boxes, dtype=np.float32)


def create_similarity_pairs(num_pairs: int = 10, feature_dim: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    创建相似/不相似特征对用于测试
    
    Args:
        num_pairs: 对数
        feature_dim: 特征维度
        
    Returns:
        特征1, 特征2, 标签(1相似, 0不相似)
    """
    features1 = []
    features2 = []
    labels = []
    
    for _ in range(num_pairs // 2):
        # 相似对 - 相同基础特征加少量噪声
        base = np.random.randn(feature_dim)
        feat1 = base + np.random.randn(feature_dim) * 0.1
        feat2 = base + np.random.randn(feature_dim) * 0.1
        features1.append(feat1)
        features2.append(feat2)
        labels.append(1)
        
        # 不相似对 - 随机特征
        feat1 = np.random.randn(feature_dim)
        feat2 = np.random.randn(feature_dim)
        features1.append(feat1)
        features2.append(feat2)
        labels.append(0)
    
    return (
        np.array(features1, dtype=np.float32),
        np.array(features2, dtype=np.float32),
        np.array(labels, dtype=np.int32)
    )
