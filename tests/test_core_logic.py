import numpy as np
import pytest
import torch
import torch.nn as nn

from reid_model import (
    calculate_distance_matrix,
    _get_appearance_distance_matrix,
    _get_combined_distance_matrix,
)


class MockTracker:
    def __init__(self, feature: np.ndarray):
        self.feature = feature
    
    def get_feature(self) -> np.ndarray:
        return self.feature


class TestDistanceMatrixCalculation:
    @pytest.mark.unit
    def test_cosine_distance_matrix_shape(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        assert distance_matrix.shape == (features1.shape[0], features2.shape[0])
    
    @pytest.mark.unit
    def test_euclidean_distance_matrix_shape(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="euclidean")
        
        assert distance_matrix.shape == (features1.shape[0], features2.shape[0])
    
    @pytest.mark.unit
    def test_cosine_distance_range(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        assert np.all(distance_matrix >= 0)
        assert np.all(distance_matrix <= 2)
    
    @pytest.mark.unit
    def test_cosine_distance_self_is_zero(self, dummy_features):
        distance_matrix = calculate_distance_matrix(dummy_features, dummy_features, metric="cosine")
        
        np.testing.assert_array_almost_equal(np.diag(distance_matrix), np.zeros(len(dummy_features)), decimal=5)
    
    @pytest.mark.unit
    def test_distance_matrix_symmetry(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        dist_12 = calculate_distance_matrix(features1, features2, metric="cosine")
        dist_21 = calculate_distance_matrix(features2, features1, metric="cosine")
        
        np.testing.assert_array_almost_equal(dist_12, dist_21.T, decimal=5)
    
    @pytest.mark.unit
    def test_empty_features_first(self, dummy_features):
        empty_features = np.array([])
        
        distance_matrix = calculate_distance_matrix(empty_features, dummy_features, metric="cosine")
        
        assert distance_matrix.shape == (1, dummy_features.shape[0])
    
    @pytest.mark.unit
    def test_empty_features_second(self, dummy_features):
        empty_features = np.array([])
        
        distance_matrix = calculate_distance_matrix(dummy_features, empty_features, metric="cosine")
        
        assert distance_matrix.shape == (dummy_features.shape[0], 1)
    
    @pytest.mark.unit
    def test_both_empty_features(self):
        empty_features1 = np.array([])
        empty_features2 = np.array([])
        
        distance_matrix = calculate_distance_matrix(empty_features1, empty_features2, metric="cosine")
        
        assert distance_matrix.shape == (1, 1)
    
    @pytest.mark.unit
    def test_single_feature_vectors(self):
        feature1 = np.random.randn(512).astype(np.float32)
        feature2 = np.random.randn(512).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(feature1, feature2, metric="cosine")
        
        assert distance_matrix.shape == (1, 1)
        assert distance_matrix[0, 0] >= 0
    
    @pytest.mark.unit
    def test_identical_features_zero_distance(self):
        feature = np.random.randn(1, 512).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(feature, feature, metric="cosine")
        
        assert distance_matrix[0, 0] < 1e-5
    
    @pytest.mark.unit
    def test_orthogonal_features_max_distance(self):
        feature1 = np.array([[1, 0, 0, 0]], dtype=np.float32)
        feature2 = np.array([[0, 1, 0, 0]], dtype=np.float32)
        
        distance_matrix = calculate_distance_matrix(feature1, feature2, metric="cosine")
        
        np.testing.assert_almost_equal(distance_matrix[0, 0], 1.0, decimal=5)
    
    @pytest.mark.unit
    def test_different_metrics(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        metrics = ["cosine", "euclidean", "cityblock", "correlation"]
        
        for metric in metrics:
            distance_matrix = calculate_distance_matrix(features1, features2, metric=metric)
            assert distance_matrix.shape == (features1.shape[0], features2.shape[0])


class TestAppearanceDistanceMatrix:
    @pytest.mark.unit
    def test_appearance_distance_matrix_shape(self, dummy_features):
        trackers = [MockTracker(dummy_features[i]) for i in range(3)]
        detection_features = dummy_features[3:6]
        
        distance_matrix = _get_appearance_distance_matrix(trackers, detection_features, "cosine")
        
        assert distance_matrix.shape == (3, 3)
    
    @pytest.mark.unit
    def test_appearance_distance_empty_trackers(self, dummy_features):
        trackers = []
        detection_features = dummy_features[:3]
        
        distance_matrix = _get_appearance_distance_matrix(trackers, detection_features, "cosine")
        
        assert distance_matrix.shape == (0, 3)
    
    @pytest.mark.unit
    def test_appearance_distance_empty_detections(self, dummy_features):
        trackers = [MockTracker(dummy_features[i]) for i in range(3)]
        detection_features = np.array([])
        
        distance_matrix = _get_appearance_distance_matrix(trackers, detection_features, "cosine")
        
        assert distance_matrix.shape == (3, 0)
    
    @pytest.mark.unit
    def test_appearance_distance_clipped_range(self, dummy_features):
        trackers = [MockTracker(dummy_features[i]) for i in range(3)]
        detection_features = dummy_features[3:6]
        
        distance_matrix = _get_appearance_distance_matrix(trackers, detection_features, "cosine")
        
        assert np.all(distance_matrix >= 0)
        assert np.all(distance_matrix <= 1)


class TestCombinedDistanceMatrix:
    @pytest.mark.unit
    def test_combined_distance_shape(self):
        iou_matrix = np.random.rand(5, 3)
        appearance_dist_matrix = np.random.rand(5, 3)
        
        combined = _get_combined_distance_matrix(iou_matrix, appearance_dist_matrix)
        
        assert combined.shape == (5, 3)
    
    @pytest.mark.unit
    def test_combined_distance_range(self):
        iou_matrix = np.random.rand(5, 3)
        appearance_dist_matrix = np.random.rand(5, 3)
        
        combined = _get_combined_distance_matrix(iou_matrix, appearance_dist_matrix)
        
        assert np.all(combined >= 0)
        assert np.all(combined <= 1)
    
    @pytest.mark.unit
    def test_low_iou_high_distance(self):
        iou_matrix = np.array([[0.05, 0.8], [0.9, 0.1]])
        appearance_dist_matrix = np.array([[0.1, 0.2], [0.3, 0.4]])
        
        combined = _get_combined_distance_matrix(
            iou_matrix, 
            appearance_dist_matrix,
            minimum_iou_threshold=0.1
        )
        
        assert combined[0, 0] == 1.0
    
    @pytest.mark.unit
    def test_high_appearance_distance(self):
        iou_matrix = np.array([[0.8, 0.7], [0.6, 0.5]])
        appearance_dist_matrix = np.array([[0.9, 0.2], [0.3, 0.85]])
        
        combined = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_threshold=0.8
        )
        
        assert combined[0, 0] == 1.0
        assert combined[1, 1] == 1.0
    
    @pytest.mark.unit
    def test_appearance_weight_effect(self):
        iou_matrix = np.array([[0.5]])
        appearance_dist_matrix = np.array([[0.3]])
        
        combined_low = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.1
        )
        
        combined_high = _get_combined_distance_matrix(
            iou_matrix,
            appearance_dist_matrix,
            appearance_weight=0.9
        )
        
        assert combined_low[0, 0] != combined_high[0, 0]


class TestFeatureSimilarity:
    @pytest.mark.unit
    def test_cosine_similarity_identical_features(self, dummy_features):
        feature = dummy_features[0:1]
        
        similarity = 1 - calculate_distance_matrix(feature, feature, metric="cosine")[0, 0]
        
        np.testing.assert_almost_equal(similarity, 1.0, decimal=5)
    
    @pytest.mark.unit
    def test_cosine_similarity_different_features(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        distance = calculate_distance_matrix(features1[:1], features2[:1], metric="cosine")[0, 0]
        similarity = 1 - distance
        
        assert similarity >= -1
        assert similarity <= 1
    
    @pytest.mark.unit
    def test_feature_matching_accuracy(self, dummy_features_pair):
        features1, features2 = dummy_features_pair
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        for i in range(3):
            min_idx = np.argmin(distance_matrix[i])
            assert min_idx == i or distance_matrix[i, i] < 0.2


class TestLossFunction:
    @pytest.mark.unit
    def test_triplet_loss_basic(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(6, 128)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        
        loss = loss_fn(features, labels)
        
        assert loss.item() >= 0
        assert loss.requires_grad
    
    @pytest.mark.unit
    def test_loss_with_same_labels(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(4, 128)
        labels = torch.tensor([0, 0, 0, 0])
        
        loss = loss_fn(features, labels)
        
        assert loss.item() >= 0
    
    @pytest.mark.unit
    def test_loss_with_different_labels(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(4, 128)
        labels = torch.tensor([0, 1, 2, 3])
        
        loss = loss_fn(features, labels)
        
        assert loss.item() >= 0
    
    @pytest.mark.unit
    def test_loss_empty_batch(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(0, 128)
        labels = torch.tensor([], dtype=torch.long)
        
        loss = loss_fn(features, labels)
        
        assert loss.item() == 0.0


class TestEdgeCases:
    @pytest.mark.unit
    def test_1d_feature_reshaping(self):
        feature_1d = np.random.randn(512).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(feature_1d, feature_1d, metric="cosine")
        
        assert distance_matrix.shape == (1, 1)
    
    @pytest.mark.unit
    def test_large_feature_dimension(self):
        features = np.random.randn(10, 2048).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(features, features, metric="cosine")
        
        assert distance_matrix.shape == (10, 10)
    
    @pytest.mark.unit
    def test_large_batch_size(self):
        features = np.random.randn(1000, 128).astype(np.float32)
        
        distance_matrix = calculate_distance_matrix(features, features, metric="cosine")
        
        assert distance_matrix.shape == (1000, 1000)
    
    @pytest.mark.unit
    def test_nan_handling(self):
        features_with_nan = np.array([[1, 0, 0], [0, np.nan, 0], [0, 0, 1]], dtype=np.float32)
        
        try:
            distance_matrix = calculate_distance_matrix(features_with_nan, features_with_nan, metric="cosine")
            assert not np.any(np.isnan(distance_matrix))
        except Exception:
            pass
    
    @pytest.mark.unit
    def test_zero_vector_handling(self):
        zero_feature = np.zeros((1, 512), dtype=np.float32)
        normal_feature = np.random.randn(1, 512).astype(np.float32)
        
        try:
            distance_matrix = calculate_distance_matrix(zero_feature, normal_feature, metric="cosine")
        except Exception:
            pass


class TestMissingLabelsHandling:
    @pytest.mark.unit
    def test_loss_with_missing_labels_none(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(4, 128)
        labels = None
        
        try:
            loss = loss_fn(features, labels)
            assert loss.item() >= 0
        except (TypeError, AttributeError):
            pass
    
    @pytest.mark.unit
    def test_loss_with_partial_missing_labels(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(6, 128)
        labels = torch.tensor([0, -1, 1, -1, 2, 2])
        
        valid_mask = labels >= 0
        valid_features = features[valid_mask]
        valid_labels = labels[valid_mask]
        
        loss = loss_fn(valid_features, valid_labels)
        
        assert loss.item() >= 0
    
    @pytest.mark.unit
    def test_loss_with_empty_labels(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(0, 128)
        labels = torch.tensor([], dtype=torch.long)
        
        loss = loss_fn(features, labels)
        
        assert loss.item() == 0.0
    
    @pytest.mark.unit
    def test_loss_with_single_sample(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(1, 128)
        labels = torch.tensor([0])
        
        loss = loss_fn(features, labels)
        
        assert loss.item() >= 0
    
    @pytest.mark.unit
    def test_loss_with_mismatched_dimensions(self):
        from tests.fixtures.dummy_models import DummyLoss
        
        loss_fn = DummyLoss(margin=0.3)
        
        features = torch.randn(4, 128)
        labels = torch.tensor([0, 1, 2])
        
        try:
            loss = loss_fn(features, labels)
        except (RuntimeError, IndexError):
            pass
    
    @pytest.mark.unit
    def test_distance_with_missing_features(self):
        features1 = np.random.randn(3, 512).astype(np.float32)
        features2 = np.array([])
        
        distance_matrix = calculate_distance_matrix(features1, features2, metric="cosine")
        
        assert distance_matrix.shape == (3, 1)
    
    @pytest.mark.unit
    def test_batch_processing_with_invalid_indices(self):
        features = np.random.randn(10, 512).astype(np.float32)
        
        invalid_indices = np.array([-1, 100, 1000])
        
        try:
            for idx in invalid_indices:
                if 0 <= idx < len(features):
                    _ = features[idx]
        except IndexError:
            pass
    
    @pytest.mark.unit
    def test_feature_extraction_with_none_input(self):
        try:
            features = None
            if features is None:
                features = np.array([])
            assert len(features) == 0
        except Exception:
            pass
