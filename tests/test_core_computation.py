#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心计算逻辑单元测试
测试距离矩阵计算、相似度计算、损失函数等
"""
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist

from reid_model import (
    calculate_distance_matrix,
    _get_appearance_distance_matrix,
    _get_combined_distance_matrix
)


@pytest.mark.unit
class TestDistanceMatrixCalculation:
    """测试距离矩阵计算"""
    
    def test_cosine_distance_basic(self):
        """测试基本的余弦距离计算"""
        features1 = np.array([
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=np.float32)
        
        features2 = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        # 验证形状
        assert distance_matrix.shape == (2, 3)
        
        # 相同向量距离应为 0
        assert distance_matrix[0, 0] == pytest.approx(0.0, abs=1e-6)
        assert distance_matrix[1, 1] == pytest.approx(0.0, abs=1e-6)
        
        # 正交向量距离应为 1
        assert distance_matrix[0, 1] == pytest.approx(1.0, abs=1e-6)
        assert distance_matrix[0, 2] == pytest.approx(1.0, abs=1e-6)
    
    def test_euclidean_distance(self):
        """测试欧氏距离计算"""
        features1 = np.array([
            [0, 0, 0],
            [1, 1, 1]
        ], dtype=np.float32)
        
        features2 = np.array([
            [3, 4, 0],  # 距离 [0,0,0] 为 5
        ], dtype=np.float32)
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="euclidean")
        
        assert distance_matrix.shape == (2, 1)
        assert distance_matrix[0, 0] == pytest.approx(5.0, abs=1e-5)
    
    def test_distance_matrix_empty_input(self):
        """测试空输入的处理"""
        # 空 features1
        features1 = np.array([]).reshape(0, 128)
        features2 = np.random.randn(5, 128).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(features1, features2)
        assert distance_matrix.shape == (0, 5)
        
        # 空 features2
        features1 = np.random.randn(3, 128).astype(np.float32)
        features2 = np.array([]).reshape(0, 128)
        
        distance_matrix = calculate_distance_matrix(features1, features2)
        assert distance_matrix.shape == (3, 0)
        
        # 两者都为空
        features1 = np.array([]).reshape(0, 128)
        features2 = np.array([]).reshape(0, 128)
        
        distance_matrix = calculate_distance_matrix(features1, features2)
        assert distance_matrix.shape == (0, 0)
    
    def test_distance_matrix_1d_input(self):
        """测试 1D 输入自动 reshape"""
        features1 = np.array([1, 0, 0], dtype=np.float32)  # 1D
        features2 = np.array([
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=np.float32)
        
        distance_matrix = calculate_distance_matrix(features1, features2)
        
        # 应该自动 reshape 为 (1, 3) 和 (2, 3)
        assert distance_matrix.shape == (1, 2)
        assert distance_matrix[0, 0] == pytest.approx(0.0, abs=1e-6)
    
    def test_distance_matrix_different_metrics(self):
        """测试不同距离度量"""
        features1 = np.random.randn(3, 64).astype(np.float32)
        features2 = np.random.randn(5, 64).astype(np.float32)
        
        metrics = ["cosine", "euclidean", "cityblock", "correlation"]
        
        for metric in metrics:
            distance_matrix = calculate_distance_matrix(features1, features2, metric=metric)
            assert distance_matrix.shape == (3, 5)
            assert not np.isnan(distance_matrix).any()
            assert not np.isinf(distance_matrix).any()
    
    def test_distance_matrix_dimension_mismatch(self):
        """测试维度不匹配的处理"""
        features1 = np.random.randn(3, 64).astype(np.float32)
        features2 = np.random.randn(5, 128).astype(np.float32)  # 不同维度
        
        # 应该返回空矩阵而不是崩溃
        distance_matrix = calculate_distance_matrix(features1, features2)
        assert distance_matrix.shape == (3, 5)


@pytest.mark.unit
class TestSimilarityComputation:
    """测试相似度计算"""
    
    def test_cosine_similarity_from_distance(self):
        """测试从距离计算相似度"""
        features1 = np.random.randn(3, 128).astype(np.float32)
        features2 = np.random.randn(5, 128).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        # 余弦相似度 = 1 - 余弦距离
        similarity_matrix = 1 - distance_matrix
        
        # 验证相似度范围
        assert similarity_matrix.min() >= -1.0
        assert similarity_matrix.max() <= 1.0
    
    def test_feature_normalization(self):
        """测试特征归一化"""
        features = np.random.randn(10, 128).astype(np.float32)
        
        # L2 归一化
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized_features = features / (norms + 1e-8)
        
        # 验证归一化后的范数
        new_norms = np.linalg.norm(normalized_features, axis=1)
        assert np.allclose(new_norms, 1.0, atol=1e-5)
    
    def test_similarity_consistency(self):
        """测试相似度计算的一致性"""
        features = np.random.randn(5, 128).astype(np.float32)
        
        # 计算自身与自身的相似度
        distance_matrix = calculate_distance_matrix(features, features, metric="cosine")
        
        # 对角线应该接近 0（自身与自身的距离）
        np.testing.assert_array_almost_equal(np.diag(distance_matrix), 0.0, decimal=5)
        
        # 矩阵应该对称
        np.testing.assert_array_almost_equal(distance_matrix, distance_matrix.T, decimal=5)


@pytest.mark.unit
class TestAppearanceDistanceMatrix:
    """测试外观距离矩阵计算（跟踪器使用）"""
    
    def test_appearance_distance_basic(self):
        """测试基本外观距离计算"""
        # 创建 mock 跟踪器
        class MockTracker:
            def __init__(self, feature):
                self._feature = feature
            
            def get_feature(self):
                return self._feature
        
        # 创建跟踪器和检测特征
        track_features = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        detection_features = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0]
        ], dtype=np.float32)
        
        trackers = [MockTracker(f) for f in track_features]
        
        distance_matrix = _get_appearance_distance_matrix(
            trackers, detection_features, distance_metric="cosine"
        )
        
        # 验证形状
        assert distance_matrix.shape == (2, 3)
        
        # 验证距离被裁剪到 [0, 1]
        assert distance_matrix.min() >= 0.0
        assert distance_matrix.max() <= 1.0
    
    def test_appearance_distance_empty(self):
        """测试空输入的外观距离"""
        detection_features = np.random.randn(3, 128).astype(np.float32)
        
        # 空跟踪器列表
        distance_matrix = _get_appearance_distance_matrix(
            [], detection_features, distance_metric="cosine"
        )
        assert distance_matrix.shape == (0, 3)
        
        # 空检测特征
        class MockTracker:
            def get_feature(self):
                return np.random.randn(128).astype(np.float32)
        
        trackers = [MockTracker() for _ in range(3)]
        distance_matrix = _get_appearance_distance_matrix(
            trackers, np.array([]).reshape(0, 128), distance_metric="cosine"
        )
        assert distance_matrix.shape == (3, 0)


@pytest.mark.unit
class TestCombinedDistanceMatrix:
    """测试组合距离矩阵计算"""
    
    def test_combined_distance_basic(self):
        """测试基本组合距离计算"""
        iou_matrix = np.array([
            [0.8, 0.3, 0.1],
            [0.2, 0.9, 0.4]
        ], dtype=np.float32)
        
        appearance_dist_matrix = np.array([
            [0.2, 0.8, 0.9],
            [0.7, 0.1, 0.6]
        ], dtype=np.float32)
        
        combined_dist = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.5,
            minimum_iou_threshold=0.1,
            appearance_threshold=0.8
        )
        
        # 验证形状
        assert combined_dist.shape == (2, 3)
        
        # 验证距离范围
        assert combined_dist.min() >= 0.0
        assert combined_dist.max() <= 1.0
    
    def test_combined_distance_iou_threshold(self):
        """测试 IOU 阈值处理"""
        iou_matrix = np.array([
            [0.05, 0.9],  # 第一个 IOU 低于阈值
        ], dtype=np.float32)
        
        appearance_dist_matrix = np.array([
            [0.3, 0.3],
        ], dtype=np.float32)
        
        combined_dist = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.5,
            minimum_iou_threshold=0.1,
            appearance_threshold=0.8
        )
        
        # IOU < 0.1 的位置应该被设置为高距离 (1.0)
        assert combined_dist[0, 0] == 1.0
        # IOU >= 0.1 的位置应该正常计算
        assert combined_dist[0, 1] < 1.0
    
    def test_combined_distance_appearance_threshold(self):
        """测试外观距离阈值处理"""
        iou_matrix = np.array([
            [0.9, 0.9],
        ], dtype=np.float32)
        
        appearance_dist_matrix = np.array([
            [0.3, 0.9],  # 第二个外观距离超过阈值
        ], dtype=np.float32)
        
        combined_dist = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.5,
            minimum_iou_threshold=0.1,
            appearance_threshold=0.8
        )
        
        # 外观距离 > 0.8 的位置应该被设置为高距离
        assert combined_dist[0, 1] == 1.0
        # 外观距离 <= 0.8 的位置应该正常计算
        assert combined_dist[0, 0] < 1.0
    
    def test_combined_distance_weight_effect(self):
        """测试外观权重的影响"""
        iou_matrix = np.array([
            [0.5],
        ], dtype=np.float32)
        
        appearance_dist_matrix = np.array([
            [0.5],
        ], dtype=np.float32)
        
        # 不同权重下的结果
        weights = [0.0, 0.3, 0.5, 0.7, 1.0]
        results = []
        
        for weight in weights:
            combined_dist = _get_combined_distance_matrix(
                iou_matrix,
                appearance_dist_matrix,
                appearance_weight=weight,
                minimum_iou_threshold=0.0,
                appearance_threshold=1.0
            )
            results.append(combined_dist[0, 0])
        
        # 权重为 0 时，距离应该只取决于 IOU
        assert results[0] == pytest.approx(0.5, abs=1e-5)
        
        # 权重为 1 时，距离应该只取决于外观
        assert results[-1] == pytest.approx(0.5, abs=1e-5)


@pytest.mark.unit
class TestLossFunctions:
    """测试损失函数"""
    
    def test_triplet_loss_basic(self):
        """测试基本的三元组损失"""
        # 创建 anchor, positive, negative 特征
        anchor = torch.randn(4, 128)
        positive = anchor + torch.randn(4, 128) * 0.1  # 接近 anchor
        negative = anchor + torch.randn(4, 128) * 2.0  # 远离 anchor
        
        # 计算三元组损失
        margin = 0.3
        loss = F.triplet_margin_loss(anchor, positive, negative, margin=margin)
        
        # 损失应该是标量
        assert loss.ndim == 0
        assert loss.item() >= 0.0
    
    def test_cross_entropy_loss(self):
        """测试交叉熵损失"""
        # 模拟分类输出
        logits = torch.randn(8, 10)  # 8 个样本，10 个类别
        labels = torch.randint(0, 10, (8,))
        
        loss = F.cross_entropy(logits, labels)
        
        assert loss.ndim == 0
        assert loss.item() >= 0.0
    
    def test_mse_loss(self):
        """测试 MSE 损失"""
        predictions = torch.randn(10, 128)
        targets = torch.randn(10, 128)
        
        loss = F.mse_loss(predictions, targets)
        
        assert loss.ndim == 0
        assert loss.item() >= 0.0


@pytest.mark.unit
class TestBatchProcessing:
    """测试批处理计算"""
    
    def test_batch_distance_computation(self):
        """测试批量距离计算"""
        batch_size = 16
        num_queries = 100
        feature_dim = 128
        
        query_features = np.random.randn(num_queries, feature_dim).astype(np.float32)
        gallery_features = np.random.randn(1000, feature_dim).astype(np.float32)
        
        # 批量计算距离
        all_distances = []
        for i in range(0, num_queries, batch_size):
            batch = query_features[i:i+batch_size]
            distances = calculate_distance_matrix(batch, gallery_features, metric="cosine")
            all_distances.append(distances)
        
        # 合并结果
        full_distance_matrix = np.vstack(all_distances)
        
        # 验证结果与直接计算一致
        expected = calculate_distance_matrix(query_features, gallery_features, metric="cosine")
        np.testing.assert_array_almost_equal(full_distance_matrix, expected, decimal=5)
    
    def test_top_k_retrieval(self):
        """测试 Top-K 检索"""
        query_features = np.random.randn(5, 128).astype(np.float32)
        gallery_features = np.random.randn(100, 128).astype(np.float32)
        
        # 计算距离矩阵
        distance_matrix = calculate_distance_matrix(query_features, gallery_features, metric="cosine")
        
        # Top-5 检索
        k = 5
        top_k_indices = np.argsort(distance_matrix, axis=1)[:, :k]
        top_k_distances = np.take_along_axis(distance_matrix, top_k_indices, axis=1)
        
        # 验证结果
        assert top_k_indices.shape == (5, k)
        assert top_k_distances.shape == (5, k)
        
        # 验证距离是排序的
        for i in range(5):
            assert np.all(np.diff(top_k_distances[i]) >= 0)


@pytest.mark.unit
class TestNumericalStability:
    """测试数值稳定性"""
    
    def test_zero_vector_handling(self):
        """测试零向量处理"""
        features1 = np.array([
            [0, 0, 0],  # 零向量
            [1, 0, 0]
        ], dtype=np.float32)
        
        features2 = np.array([
            [1, 0, 0],
            [0, 0, 0]  # 零向量
        ], dtype=np.float32)
        
        # 应该能够处理而不崩溃
        distance_matrix = calculate_distance_matrix(features1, features2)
        
        # 检查结果是否合理
        assert distance_matrix.shape == (2, 2)
        # 零向量会产生 NaN，这是预期的行为（cosine 距离对零向量未定义）
        # 我们主要验证代码不会崩溃
    
    def test_very_large_values(self):
        """测试极大值处理"""
        features1 = np.random.randn(3, 128).astype(np.float32) * 1e6
        features2 = np.random.randn(5, 128).astype(np.float32) * 1e6
        
        distance_matrix = calculate_distance_matrix(features1, features2)
        
        assert not np.isnan(distance_matrix).any()
        assert not np.isinf(distance_matrix).any()
    
    def test_very_small_values(self):
        """测试极小值处理"""
        features1 = np.random.randn(3, 128).astype(np.float32) * 1e-8
        features2 = np.random.randn(5, 128).astype(np.float32) * 1e-8
        
        distance_matrix = calculate_distance_matrix(features1, features2)
        
        assert not np.isnan(distance_matrix).any()
