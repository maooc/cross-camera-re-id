"""
Dummy Dataset Generator for Testing
生成小型测试数据集，包含多个人物的多张图片和对应ID标签
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


DATASET_CONFIG = {
    "num_persons": 5,
    "images_per_person": 4,
    "image_size": (256, 128),
    "seed": 42
}


def generate_person_image(
    person_id: int,
    image_idx: int,
    image_size: Tuple[int, int] = (256, 128),
    seed: int = None
) -> np.ndarray:
    """
    为特定人员生成一张合成图像
    
    Args:
        person_id: 人员ID
        image_idx: 该人员的图像索引
        image_size: 图像尺寸 (height, width)
        seed: 随机种子
    
    Returns:
        生成的图像数组
    """
    if seed is not None:
        np.random.seed(seed + person_id * 100 + image_idx)
    
    height, width = image_size
    
    base_colors = [
        (200, 100, 100),
        (100, 200, 100),
        (100, 100, 200),
        (200, 200, 100),
        (200, 100, 200),
    ]
    
    base_color = base_colors[person_id % len(base_colors)]
    
    variation = np.random.randint(-30, 30, 3)
    person_color = np.clip(np.array(base_color) + variation, 0, 255).astype(np.uint8)
    
    img = np.random.randint(20, 60, (height, width, 3), dtype=np.uint8)
    
    body_top = int(height * 0.15)
    body_bottom = int(height * 0.85)
    body_left = int(width * 0.2)
    body_right = int(width * 0.8)
    
    img[body_top:body_bottom, body_left:body_right] = person_color
    
    head_center_x = width // 2
    head_center_y = int(height * 0.12)
    head_radius = int(width * 0.15)
    
    skin_color = np.array([220, 180, 160])
    skin_variation = np.random.randint(-20, 20, 3)
    skin_color = np.clip(skin_color + skin_variation, 0, 255).astype(np.uint8)
    
    cv2.circle(img, (head_center_x, head_center_y), head_radius, tuple(skin_color.tolist()), -1)
    
    noise = np.random.randint(0, 15, (height, width, 3), dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    if np.random.random() > 0.5:
        shift = np.random.randint(-5, 5)
        M = np.float32([[1, 0, shift], [0, 1, 0]])
        img = cv2.warpAffine(img, M, (width, height))
    
    brightness = np.random.uniform(0.8, 1.2)
    img = np.clip(img * brightness, 0, 255).astype(np.uint8)
    
    return img


def create_dummy_dataset(
    output_dir: str,
    num_persons: int = 5,
    images_per_person: int = 4,
    image_size: Tuple[int, int] = (256, 128),
    seed: int = 42
) -> Dict:
    """
    创建完整的dummy数据集
    
    Args:
        output_dir: 输出目录
        num_persons: 人员数量
        images_per_person: 每人的图像数量
        image_size: 图像尺寸
        seed: 随机种子
    
    Returns:
        数据集信息字典
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    images_dir = output_path / "images"
    images_dir.mkdir(exist_ok=True)
    
    annotations = {
        "dataset_name": "dummy_reid_dataset",
        "num_persons": num_persons,
        "images_per_person": images_per_person,
        "image_size": image_size,
        "samples": []
    }
    
    image_id = 0
    for person_id in range(1, num_persons + 1):
        person_dir = images_dir / f"person_{person_id:04d}"
        person_dir.mkdir(exist_ok=True)
        
        for img_idx in range(images_per_person):
            img = generate_person_image(
                person_id=person_id,
                image_idx=img_idx,
                image_size=image_size,
                seed=seed
            )
            
            img_filename = f"person_{person_id:04d}_img{img_idx:04d}.jpg"
            img_path = person_dir / img_filename
            
            cv2.imwrite(str(img_path), img)
            
            annotations["samples"].append({
                "image_id": image_id,
                "image_path": str(img_path.relative_to(output_path)),
                "person_id": person_id,
                "camera_id": (img_idx % 2) + 1,
                "frame_id": img_idx
            })
            
            image_id += 1
    
    annotations_path = output_path / "annotations.json"
    with open(annotations_path, 'w', encoding='utf-8') as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)
    
    train_test_split = {
        "train": [],
        "test": []
    }
    
    for sample in annotations["samples"]:
        if sample["image_id"] % 4 < 3:
            train_test_split["train"].append(sample["image_id"])
        else:
            train_test_split["test"].append(sample["image_id"])
    
    split_path = output_path / "train_test_split.json"
    with open(split_path, 'w', encoding='utf-8') as f:
        json.dump(train_test_split, f, indent=2)
    
    query_gallery_split = {
        "query": [],
        "gallery": []
    }
    
    for sample in annotations["samples"]:
        if sample["camera_id"] == 1:
            query_gallery_split["query"].append(sample["image_id"])
        else:
            query_gallery_split["gallery"].append(sample["image_id"])
    
    qg_path = output_path / "query_gallery_split.json"
    with open(qg_path, 'w', encoding='utf-8') as f:
        json.dump(query_gallery_split, f, indent=2)
    
    return annotations


def load_dummy_dataset(dataset_dir: str) -> Tuple[List[np.ndarray], List[int], Dict]:
    """
    加载dummy数据集
    
    Args:
        dataset_dir: 数据集目录
    
    Returns:
        (images, labels, metadata) 元组
    """
    dataset_path = Path(dataset_dir)
    
    annotations_path = dataset_path / "annotations.json"
    with open(annotations_path, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    images = []
    labels = []
    
    for sample in annotations["samples"]:
        img_path = dataset_path / sample["image_path"]
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)
            labels.append(sample["person_id"])
    
    return images, labels, annotations


class DummyDataset:
    """Dummy数据集类，提供类似PyTorch Dataset的接口"""
    
    def __init__(self, dataset_dir: str, split: str = "train"):
        """
        初始化数据集
        
        Args:
            dataset_dir: 数据集目录
            split: 数据集划分 ("train", "test", "query", "gallery")
        """
        self.dataset_path = Path(dataset_dir)
        
        with open(self.dataset_path / "annotations.json", 'r') as f:
            self.annotations = json.load(f)
        
        if split in ["train", "test"]:
            split_file = self.dataset_path / "train_test_split.json"
        else:
            split_file = self.dataset_path / "query_gallery_split.json"
        
        with open(split_file, 'r') as f:
            splits = json.load(f)
        
        self.split_ids = set(splits.get(split, []))
        
        self.samples = [
            s for s in self.annotations["samples"]
            if s["image_id"] in self.split_ids
        ]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int, Dict]:
        """
        获取单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            (image, label, metadata) 元组
        """
        sample = self.samples[idx]
        img_path = self.dataset_path / sample["image_path"]
        image = cv2.imread(str(img_path))
        label = sample["person_id"]
        metadata = {
            "image_id": sample["image_id"],
            "camera_id": sample["camera_id"],
            "frame_id": sample["frame_id"]
        }
        return image, label, metadata
    
    def get_person_images(self, person_id: int) -> List[np.ndarray]:
        """获取特定人员的所有图像"""
        images = []
        for sample in self.samples:
            if sample["person_id"] == person_id:
                img_path = self.dataset_path / sample["image_path"]
                img = cv2.imread(str(img_path))
                if img is not None:
                    images.append(img)
        return images
    
    def get_num_classes(self) -> int:
        """获取类别数（人员数）"""
        person_ids = set(s["person_id"] for s in self.samples)
        return len(person_ids)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成Dummy ReID数据集")
    parser.add_argument(
        "--output-dir",
        default="tests/fixtures/dummy_dataset",
        help="输出目录"
    )
    parser.add_argument(
        "--num-persons",
        type=int,
        default=5,
        help="人员数量"
    )
    parser.add_argument(
        "--images-per-person",
        type=int,
        default=4,
        help="每人的图像数量"
    )
    
    args = parser.parse_args()
    
    print(f"生成Dummy数据集到: {args.output_dir}")
    annotations = create_dummy_dataset(
        output_dir=args.output_dir,
        num_persons=args.num_persons,
        images_per_person=args.images_per_person
    )
    
    print(f"生成完成:")
    print(f"  - 人员数: {annotations['num_persons']}")
    print(f"  - 每人图像数: {annotations['images_per_person']}")
    print(f"  - 总图像数: {len(annotations['samples'])}")
