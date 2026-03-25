# -*- coding: utf-8 -*-
"""
核心计算逻辑测试
"""
import pytest
import numpy as np
import torch
import sys
sys.path.insert(0, '.')
from reid_model import (
    calculate_distance_matrix,
    _get_combined_distance_matrix,
    get_logger
)

logger = get_logger(__name__)


class TestDistanceMatrix:
    """距离矩阵计算测试"""

    def test_calculate_cosine_distance(self, sample_features):
        """测试余弦距离计算"""
        features1 = sample_features[:2]
        features2 = sample_features[2:]
        
        dist_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        # 验证输出形状
        assert dist_matrix.shape == (len(features1), len(features2))
        
        # 验证余弦距离范围[0, 2]
        assert np.all(dist_matrix >= -1e-6)  # 允许小的数值误差
        assert np.all(dist_matrix <= 2.0 + 1e-6)
        
        # 验证对称特性（当features1=features2时）
        dist_matrix_same = calculate_distance_matrix(features1, features1, metric="cosine")
        np.testing.assert_array_almost_equal(
            dist_matrix_same, 
            dist_matrix_same.T,
            decimal=5
        )

    def test_calculate_euclidean_distance(self, sample_features):
        """测试欧氏距离计算"""
        features1 = sample_features[:3]
        features2 = sample_features[3:]
        
        dist_matrix = calculate_distance_matrix(features1, features2, metric="euclidean")
        
        # 验证输出形状
        assert dist_matrix.shape == (len(features1), len(features2))
        
        # 欧氏距离非负
        assert np.all(dist_matrix >= -1e-6)
        
        # 自距离为0
        dist_matrix_same = calculate_distance_matrix(features1, features1, metric="euclidean")
        for i in range(len(features1)):
            assert abs(dist_matrix_same[i, i]) < 1e-6

    def test_distance_matrix_with_empty_input(self, sample_features):
        """测试空输入的距离矩阵计算"""
        # 使用正确形状的空特征数组 (0, feature_dim)
        empty_features_2d = np.zeros((0, 256))
        features = sample_features[:3]
        
        # 特征1为空
        dist_matrix1 = calculate_distance_matrix(empty_features_2d, features)
        assert dist_matrix1.shape == (0, len(features))
        
        # 特征2为空
        dist_matrix2 = calculate_distance_matrix(features, empty_features_2d)
        assert dist_matrix2.shape == (len(features), 0)
        
        # 两者都为空
        dist_matrix3 = calculate_distance_matrix(empty_features_2d, empty_features_2d)
        assert dist_matrix3.shape == (0, 0)

    def test_distance_matrix_single_dimension(self, single_feature, sample_features):
        """测试单维度特征输入"""
        # 单个特征（1D数组）
        dist_matrix = calculate_distance_matrix(single_feature, sample_features)
        assert dist_matrix.shape == (1, len(sample_features))
        
        # 两个都是单个特征
        dist_matrix2 = calculate_distance_matrix(single_feature, single_feature)
        assert dist_matrix2.shape == (1, 1)

    def test_unsupported_metric_handling(self, sample_features):
        """测试不支持的距离度量处理"""
        features1 = sample_features[:2]
        features2 = sample_features[2:]
        
        # 使用不支持的度量应该返回空矩阵（或处理异常）
        dist_matrix = calculate_distance_matrix(features1, features2, metric="unsupported_metric")
        # 确保函数不会崩溃
        assert dist_matrix is not None


class TestSimilarityCalculation:
    """相似度计算测试"""

    def test_cosine_similarity_range(self, sample_features):
        """测试余弦相似度范围"""
        features1 = sample_features[:3]
        features2 = sample_features[3:]
        
        dist_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        similarity = 1 - dist_matrix  # 余弦相似度 = 1 - 余弦距离
        
        # 余弦相似度范围[-1, 1]
        assert np.all(similarity >= -1.0 - 1e-6)
        assert np.all(similarity <= 1.0 + 1e-6)

    def test_identical_features_similarity(self):
        """测试相同特征的相似度"""
        feat = np.random.randn(256).astype(np.float32)
        
        dist_matrix = calculate_distance_matrix(feat, feat, metric="cosine")
        similarity = 1 - dist_matrix
        
        # 相同特征相似度应接近1
        assert abs(similarity[0, 0] - 1.0) < 1e-5

    def test_orthogonal_features_similarity(self):
        """测试正交特征的相似度"""
        # 创建正交特征
        feat1 = np.array([1, 0, 0, 0], dtype=np.float32)
        feat2 = np.array([0, 1, 0, 0], dtype=np.float32)
        
        dist_matrix = calculate_distance_matrix(feat1, feat2, metric="cosine")
        similarity = 1 - dist_matrix
        
        # 正交特征的余弦相似度应接近0
        assert abs(similarity[0, 0]) < 1e-5

    def test_opposite_features_similarity(self):
        """测试相反特征的相似度"""
        feat1 = np.array([1, 1, 1], dtype=np.float32)
        feat2 = np.array([-1, -1, -1], dtype=np.float32)
        
        dist_matrix = calculate_distance_matrix(feat1, feat2, metric="cosine")
        similarity = 1 - dist_matrix
        
        # 相反特征的余弦相似度应接近-1
        assert abs(similarity[0, 0] + 1.0) < 1e-5


class TestCombinedDistanceMatrix:
    """组合距离矩阵测试"""

    def test_combined_distance_basic(self):
        """测试基本的组合距离计算"""
        num_trackers = 3
        num_detections = 4
        
        # 创建随机IOU矩阵 [0, 1]
        iou_matrix = np.random.rand(num_trackers, num_detections)
        
        # 创建随机外观距离矩阵 [0, 1]
        appearance_dist_matrix = np.random.rand(num_trackers, num_detections)
        
        combined = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.5,
            minimum_iou_threshold=0.1,
            appearance_threshold=0.8
        )
        
        # 验证输出形状
        assert combined.shape == (num_trackers, num_detections)
        
        # 验证距离范围 [0, 1]
        assert np.all(combined >= -1e-6)
        assert np.all(combined <= 1.0 + 1e-6)

    def test_combined_distance_appearance_weight(self):
        """测试外观权重参数"""
        iou_matrix = np.array([[0.8, 0.2], [0.3, 0.7]])
        appearance_dist_matrix = np.array([[0.1, 0.9], [0.8, 0.2]])
        
        # 高外观权重
        combined_high = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.9
        )
        
        # 低外观权重（主要是IOU距离）
        combined_low = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.1
        )
        
        # 验证权重影响
        iou_distance = 1 - iou_matrix
        
        # 当IOU较高且外观距离较小时，高外观权重应该给出较低的距离
        assert combined_high[0, 0] < combined_low[0, 0] or combined_high[0, 0] == combined_low[0, 0]

    def test_iou_threshold_masking(self):
        """测试IOU阈值掩码"""
        num_trackers = 2
        num_detections = 2
        
        # 创建IOU矩阵，一个低于阈值，一个高于阈值
        iou_matrix = np.array([[0.05, 0.5], [0.3, 0.08]])  # 0.05和0.08低于阈值0.1
        appearance_dist_matrix = np.zeros((num_trackers, num_detections))
        
        combined = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.5,
            minimum_iou_threshold=0.1,
            appearance_threshold=0.8
        )
        
        # 低于IOU阈值的位置应该被设置为高距离(1.0)
        assert combined[0, 0] == 1.0
        assert combined[1, 1] == 1.0
        
        # 高于IOU阈值的位置距离应该小于1.0
        assert combined[0, 1] < 1.0
        assert combined[1, 0] < 1.0

    def test_appearance_threshold_masking(self):
        """测试外观阈值掩码"""
        num_trackers = 2
        num_detections = 2
        
        iou_matrix = np.ones((num_trackers, num_detections)) * 0.5  # 所有IOU都高于阈值
        # 创建外观距离矩阵，一个高于阈值，一个低于阈值
        appearance_dist_matrix = np.array([[0.9, 0.5], [0.3, 0.85]])  # 0.9和0.85高于阈值0.8
        
        combined = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.5,
            minimum_iou_threshold=0.1,
            appearance_threshold=0.8
        )
        
        # 高于外观阈值的位置应该被设置为高距离(1.0)
        assert combined[0, 0] == 1.0
        assert combined[1, 1] == 1.0
        
        # 低于外观阈值的位置距离应该小于1.0
        assert combined[0, 1] < 1.0
        assert combined[1, 0] < 1.0

    def test_combined_distance_edge_cases(self):
        """测试组合距离的边缘情况"""
        # 空矩阵
        empty_iou = np.zeros((0, 0))
        empty_appearance = np.zeros((0, 0))
        
        combined = _get_combined_distance_matrix(empty_iou, empty_appearance)
        assert combined.shape == (0, 0)
        
        # 全零矩阵
        zero_iou = np.zeros((2, 2))
        zero_appearance = np.zeros((2, 2))
        
        combined2 = _get_combined_distance_matrix(zero_iou, zero_appearance)
        assert combined2.shape == (2, 2)
        assert np.all(combined2 == 1.0)  # IOU为0，都低于阈值
        
        # 全一矩阵
        one_iou = np.ones((2, 2))
        one_appearance = np.ones((2, 2))
        
        combined3 = _get_combined_distance_matrix(one_iou, one_appearance)
        assert combined3.shape == (2, 2)


class TestLossFunctions:
    """损失函数测试"""

    def test_triplet_loss_basic(self):
        """测试三元组损失基本功能"""
        # 简单的三元组损失实现用于测试
        def triplet_loss(anchor, positive, negative, margin=1.0):
            pos_dist = np.sum((anchor - positive) ** 2)
            neg_dist = np.sum((anchor - negative) ** 2)
            loss = np.maximum(0.0, pos_dist - neg_dist + margin)
            return loss
        
        # 创建特征
        anchor = np.array([1.0, 0.0], dtype=np.float32)
        positive = np.array([0.9, 0.1], dtype=np.float32)  # 与anchor相似
        negative = np.array([0.0, 1.0], dtype=np.float32)  # 与anchor不相似
        
        # 计算损失 - 好的情况（正负区分明显）
        loss_good = triplet_loss(anchor, positive, negative, margin=0.5)
        assert loss_good >= 0.0
        
        # 坏的情况 - 交换正负样本
        loss_bad = triplet_loss(anchor, negative, positive, margin=0.5)
        assert loss_bad > 0  # 应该有损失

    def test_cross_entropy_loss(self):
        """测试交叉熵损失"""
        # 简单的softmax和交叉熵实现
        def softmax(x):
            exps = np.exp(x - np.max(x, axis=-1, keepdims=True))
            return exps / np.sum(exps, axis=-1, keepdims=True)
        
        def cross_entropy_loss(logits, targets):
            probs = softmax(logits)
            n = len(targets)
            log_probs = -np.log(probs[np.arange(n), targets] + 1e-10)
            return np.mean(log_probs)
        
        # 测试数据
        logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]], dtype=np.float32)
        targets = np.array([0, 1], dtype=np.int32)  # 正确分类
        
        loss = cross_entropy_loss(logits, targets)
        assert loss > 0
        
        # 完全错误的预测
        targets_wrong = np.array([2, 0], dtype=np.int32)
        loss_wrong = cross_entropy_loss(logits, targets_wrong)
        assert loss_wrong > loss  # 损失应该更大


class TestFeatureNormalization:
    """特征归一化测试"""

    def test_l2_normalization(self, sample_features):
        """测试L2归一化"""
        features = sample_features
        
        # L2归一化
        norm = np.linalg.norm(features, ord=2, axis=1, keepdims=True)
        normalized = features / (norm + 1e-10)
        
        # 验证归一化后范数为1
        new_norm = np.linalg.norm(normalized, ord=2, axis=1)
        np.testing.assert_array_almost_equal(new_norm, np.ones(len(new_norm)), decimal=5)

    def test_l1_normalization(self, sample_features):
        """测试L1归一化"""
        features = sample_features
        
        # L1归一化
        norm = np.linalg.norm(features, ord=1, axis=1, keepdims=True)
        normalized = features / (norm + 1e-10)
        
        # 验证归一化后L1范数为1
        new_norm = np.linalg.norm(normalized, ord=1, axis=1)
        np.testing.assert_array_almost_equal(new_norm, np.ones(len(new_norm)), decimal=5)

    def test_normalization_effect_on_distance(self, sample_features):
        """测试归一化对距离计算的影响"""
        features = sample_features
        
        # 未归一化的余弦距离
        dist_unnormalized = calculate_distance_matrix(
            features[0:1], features[1:2], metric="cosine"
        )
        
        # 归一化后的余弦距离
        norm = np.linalg.norm(features, ord=2, axis=1, keepdims=True)
        normalized = features / (norm + 1e-10)
        dist_normalized = calculate_distance_matrix(
            normalized[0:1], normalized[1:2], metric="cosine"
        )
        
        # 余弦距离对归一化应该是不变的
        np.testing.assert_array_almost_equal(dist_unnormalized, dist_normalized, decimal=5)
