#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建 dummy 数据集用于测试
生成模拟的行人图片和对应的标签文件
"""
import os
import json
import numpy as np
from PIL import Image, ImageDraw
import random


def create_dummy_person_image(size=(224, 224), person_id=0, image_idx=0):
    """
    创建模拟的行人图片
    
    Args:
        size: 图片尺寸 (width, height)
        person_id: 行人ID，用于生成不同颜色的行人
        image_idx: 图片索引，用于添加变化
    
    Returns:
        PIL.Image: 生成的图片
    """
    # 创建背景
    img = Image.new('RGB', size, color=(200, 200, 200))
    draw = ImageDraw.Draw(img)
    
    # 基于 person_id 生成不同的基础颜色
    random.seed(person_id)
    base_color = (
        random.randint(50, 200),
        random.randint(50, 200),
        random.randint(50, 200)
    )
    random.seed()  # 重置随机种子
    
    # 添加一些变化（基于 image_idx）
    variation = image_idx * 5
    color = tuple(min(255, max(0, c + variation - 10)) for c in base_color)
    
    # 绘制一个简单的人形（椭圆作为身体，圆形作为头）
    center_x, center_y = size[0] // 2, size[1] // 2
    
    # 身体（椭圆）
    body_box = [
        center_x - 40,
        center_y - 20,
        center_x + 40,
        center_y + 80
    ]
    draw.ellipse(body_box, fill=color, outline=(0, 0, 0), width=2)
    
    # 头（圆形）
    head_box = [
        center_x - 25,
        center_y - 70,
        center_x + 25,
        center_y - 20
    ]
    head_color = tuple(min(255, c + 30) for c in color)
    draw.ellipse(head_box, fill=head_color, outline=(0, 0, 0), width=2)
    
    # 添加一些随机噪声模拟背景变化
    img_array = np.array(img)
    noise = np.random.randint(-10, 10, img_array.shape, dtype=np.int16)
    img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img_array)


def create_dummy_dataset(root_dir, num_persons=5, images_per_person=4):
    """
    创建完整的 dummy 数据集
    
    Args:
        root_dir: 数据集根目录
        num_persons: 模拟的行人数量
        images_per_person: 每个行人的图片数量
    
    Returns:
        dict: 数据集信息
    """
    os.makedirs(root_dir, exist_ok=True)
    
    dataset_info = {
        "num_persons": num_persons,
        "images_per_person": images_per_person,
        "total_images": num_persons * images_per_person,
        "persons": []
    }
    
    for person_id in range(num_persons):
        person_info = {
            "id": person_id,
            "images": []
        }
        
        for img_idx in range(images_per_person):
            # 创建图片
            img = create_dummy_person_image(
                size=(224, 224),
                person_id=person_id,
                image_idx=img_idx
            )
            
            # 保存图片
            filename = f"person_{person_id:03d}_img_{img_idx:02d}.jpg"
            filepath = os.path.join(root_dir, filename)
            img.save(filepath, quality=95)
            
            person_info["images"].append({
                "filename": filename,
                "path": filepath
            })
        
        dataset_info["persons"].append(person_info)
    
    # 保存数据集信息
    info_path = os.path.join(root_dir, "dataset_info.json")
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
    
    # 创建标签文件（CSV格式）
    csv_path = os.path.join(root_dir, "labels.csv")
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("filename,person_id\n")
        for person in dataset_info["persons"]:
            for img_info in person["images"]:
                f.write(f"{img_info['filename']},{person['id']}\n")
    
    return dataset_info


def create_dummy_detections(num_detections=3, image_shape=(480, 640, 3)):
    """
    创建模拟的检测结果
    
    Args:
        num_detections: 检测数量
        image_shape: 图片形状 (H, W, C)
    
    Returns:
        np.ndarray: 边界框数组 (N, 4) 格式 [x1, y1, x2, y2]
    """
    height, width = image_shape[:2]
    detections = []
    
    for i in range(num_detections):
        # 随机生成边界框
        x1 = random.randint(50, width // 2)
        y1 = random.randint(50, height // 2)
        x2 = random.randint(x1 + 50, min(width - 10, x1 + 200))
        y2 = random.randint(y1 + 100, min(height - 10, y1 + 300))
        detections.append([x1, y1, x2, y2])
    
    return np.array(detections, dtype=np.float32)


def create_dummy_frame(size=(480, 640), num_persons=2):
    """
    创建模拟的视频帧
    
    Args:
        size: 帧尺寸 (height, width)
        num_persons: 帧中的人数
    
    Returns:
        np.ndarray: BGR格式的帧图像
    """
    height, width = size
    
    # 创建背景
    frame = np.ones((height, width, 3), dtype=np.uint8) * 240
    
    for i in range(num_persons):
        # 随机位置
        x = random.randint(50, width - 150)
        y = random.randint(50, height - 200)
        
        # 绘制简单的矩形代表人
        color = tuple(random.randint(50, 200) for _ in range(3))
        
        # 身体
        cv_x, cv_y = int(x), int(y)
        cv_w, cv_h = random.randint(60, 100), random.randint(120, 180)
        frame[cv_y:cv_y+cv_h, cv_x:cv_x+cv_w] = color
        
        # 头
        head_y = cv_y - 30
        head_size = 30
        if head_y > 0:
            frame[head_y:head_y+head_size, cv_x+15:cv_x+15+head_size] = \
                tuple(min(255, c + 30) for c in color)
    
    return frame


if __name__ == "__main__":
    # 创建 dummy 数据集
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dummy_data_dir = os.path.join(script_dir, "dummy_data")
    
    print(f"Creating dummy dataset at: {dummy_data_dir}")
    info = create_dummy_dataset(dummy_data_dir, num_persons=5, images_per_person=4)
    
    print(f"Created {info['total_images']} images for {info['num_persons']} persons")
    print(f"Dataset info saved to: {os.path.join(dummy_data_dir, 'dataset_info.json')}")
    print(f"Labels saved to: {os.path.join(dummy_data_dir, 'labels.csv')}")
