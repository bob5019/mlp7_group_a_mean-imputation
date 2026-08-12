"""
test_missingness.py — src.missingness 模块的单元测试
===================================================

测试覆盖：
  1. remove_feature 不修改原 X；
  2. remove_feature 后指定列的 missing_mask 全 True；
  3. random_missing_one 每行 missing 数严格等于 1；
  4. random_missing_k 每行 missing 数严格等于 k；
  5. random_missing_k(k=0) 不产生 missing；
  6. 同一 seed 产生完全相同 mask；
  7. 不同 seed 大多数情况下产生不同 mask；
  8. mean_impute 后人工 missing 位置不存在 NaN；
  9. feature mean 只由 X_train 计算（逻辑验证）；
  10. random_missing_k(k > n_features) 抛出 ValueError。

运行方式:
    python -m pytest tests/test_missingness.py -v
    # 或者
    python tests/test_missingness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.missingness import (
    remove_feature,
    random_missing_one,
    random_missing_k,
    compute_feature_means,
    mean_impute,
    save_missing_mask,
    load_missing_mask,
)


# ================================================================
# 测试数据
# ================================================================

@pytest.fixture
def sample_X() -> np.ndarray:
    """生成测试用输入数组 (20 samples, 7 features)。"""
    rng = np.random.default_rng(123)
    return rng.normal(loc=10.0, scale=5.0, size=(20, 7))


@pytest.fixture
def sample_X_small() -> np.ndarray:
    """小样本 (5 samples, 4 features)。"""
    return np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
        [17.0, 18.0, 19.0, 20.0],
    ], dtype=np.float64)


# ================================================================
# remove_feature 测试
# ================================================================

class TestRemoveFeature:
    """remove_feature 函数的测试。"""

    def test_does_not_modify_original(self, sample_X: np.ndarray) -> None:
        """测试：remove_feature 不修改原始 X。"""
        original = sample_X.copy()
        _ = remove_feature(sample_X, feature_idx=2)
        np.testing.assert_array_equal(sample_X, original)

    def test_target_column_all_missing(self, sample_X: np.ndarray) -> None:
        """测试：指定列的 missing_mask 全为 True。"""
        X_missing, mask = remove_feature(sample_X, feature_idx=3)
        assert mask[:, 3].all(), "feature_idx=3 的 missing_mask 列应该全为 True"

        # 其他列应该全为 False
        for j in range(sample_X.shape[1]):
            if j != 3:
                assert not mask[:, j].any(), \
                    f"列 {j} 的 missing_mask 应该全为 False"

    def test_missing_positions_are_nan(self, sample_X: np.ndarray) -> None:
        """测试：缺失位置为 NaN，非缺失位置保持原值。"""
        feature_idx = 1
        X_missing, mask = remove_feature(sample_X, feature_idx=feature_idx)

        # 缺失位置应为 NaN
        assert np.isnan(X_missing[:, feature_idx]).all()

        # 非缺失位置不应为 NaN
        for j in range(sample_X.shape[1]):
            if j != feature_idx:
                assert not np.isnan(X_missing[:, j]).any()

    def test_invalid_feature_idx(self, sample_X: np.ndarray) -> None:
        """测试：非法 feature_idx 抛出 ValueError。"""
        n_features = sample_X.shape[1]
        with pytest.raises(ValueError):
            remove_feature(sample_X, feature_idx=n_features)
        with pytest.raises(ValueError):
            remove_feature(sample_X, feature_idx=-1)

    def test_invalid_1d_input(self) -> None:
        """测试：一维输入抛出 ValueError。"""
        X_1d = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            remove_feature(X_1d, feature_idx=0)


# ================================================================
# random_missing_one 测试
# ================================================================

class TestRandomMissingOne:
    """random_missing_one 函数的测试。"""

    def test_exactly_one_missing_per_sample(self, sample_X: np.ndarray) -> None:
        """测试：每条样本恰好缺失 1 个特征。"""
        _, mask = random_missing_one(sample_X, seed=42)
        missing_counts = mask.sum(axis=1)
        assert np.all(missing_counts == 1), \
            f"每条样本应恰好缺失 1 个特征，实际: {missing_counts}"

    def test_reproducibility(self, sample_X: np.ndarray) -> None:
        """测试：相同 seed 产生完全相同的 mask。"""
        _, mask1 = random_missing_one(sample_X, seed=42)
        _, mask2 = random_missing_one(sample_X, seed=42)
        np.testing.assert_array_equal(mask1, mask2)

    def test_different_seeds_different_masks(self, sample_X: np.ndarray) -> None:
        """测试：不同 seed 大多数情况产生不同 mask。"""
        _, mask1 = random_missing_one(sample_X, seed=42)
        _, mask2 = random_missing_one(sample_X, seed=123)
        # 小样本有可能碰撞，但 20 条样本 × 7 特征几乎不可能
        assert not np.array_equal(mask1, mask2), \
            "不同 seed 应产生不同的 missing mask"

    def test_does_not_modify_original(self, sample_X: np.ndarray) -> None:
        """测试：不修改原始数组。"""
        original = sample_X.copy()
        _ = random_missing_one(sample_X, seed=7)
        np.testing.assert_array_equal(sample_X, original)

    def test_missing_positions_are_nan(self, sample_X: np.ndarray) -> None:
        """测试：缺失位置为 NaN。"""
        X_missing, mask = random_missing_one(sample_X, seed=99)
        for i in range(len(X_missing)):
            for j in range(X_missing.shape[1]):
                if mask[i, j]:
                    assert np.isnan(X_missing[i, j])
                else:
                    assert not np.isnan(X_missing[i, j])


# ================================================================
# random_missing_k 测试
# ================================================================

class TestRandomMissingK:
    """random_missing_k 函数的测试。"""

    def test_exactly_k_missing_per_sample(self, sample_X: np.ndarray) -> None:
        """测试：每条样本恰好缺失 k 个特征。"""
        for k in [0, 1, 2, 3, 5, 7]:
            _, mask = random_missing_k(sample_X, k=k, seed=42)
            missing_counts = mask.sum(axis=1)
            assert np.all(missing_counts == k), \
                f"k={k}: 每条样本应缺失 {k} 个，实际: min={missing_counts.min()}, max={missing_counts.max()}"

    def test_k_zero_no_missing(self, sample_X: np.ndarray) -> None:
        """测试：k=0 时无缺失。"""
        X_missing, mask = random_missing_k(sample_X, k=0, seed=42)
        assert not mask.any(), "k=0 时 mask 应全为 False"
        np.testing.assert_array_equal(X_missing, sample_X)

    def test_reproducibility(self, sample_X: np.ndarray) -> None:
        """测试：相同 seed 和 k 产生相同 mask。"""
        for k in [1, 2, 3]:
            _, mask1 = random_missing_k(sample_X, k=k, seed=42)
            _, mask2 = random_missing_k(sample_X, k=k, seed=42)
            np.testing.assert_array_equal(mask1, mask2, err_msg=f"k={k} 时不一致")

    def test_different_k_different_masks(self, sample_X: np.ndarray) -> None:
        """测试：不同 k 值产生不同 mask。"""
        _, mask1 = random_missing_k(sample_X, k=1, seed=42)
        _, mask2 = random_missing_k(sample_X, k=2, seed=42)
        assert not np.array_equal(mask1, mask2), \
            "不同 k 应产生不同的 missing mask"

    def test_k_one_equivalent_to_random_missing_one(self, sample_X: np.ndarray) -> None:
        """测试：k=1 时功能与 random_missing_one 逻辑一致（每行恰好 1 miss）。"""
        _, mask_k1 = random_missing_k(sample_X, k=1, seed=42)
        _, mask_r1 = random_missing_one(sample_X, seed=42)
        # 使用相同 seed，check: 每行都恰好 1 miss
        assert np.all(mask_k1.sum(axis=1) == 1)
        assert np.all(mask_r1.sum(axis=1) == 1)

    def test_invalid_k_too_large(self, sample_X: np.ndarray) -> None:
        """测试：k > n_features 时抛出 ValueError。"""
        n_features = sample_X.shape[1]
        with pytest.raises(ValueError):
            random_missing_k(sample_X, k=n_features + 1, seed=42)

    def test_invalid_k_negative(self, sample_X: np.ndarray) -> None:
        """测试：k < 0 时抛出 ValueError。"""
        with pytest.raises(ValueError):
            random_missing_k(sample_X, k=-1, seed=42)

    def test_no_duplicate_missing_in_same_sample(self, sample_X: np.ndarray) -> None:
        """测试：同一条样本不会重复缺失同一个特征。

        由于我们使用 rng.choice(..., replace=False)，每条样本的缺失
        特征索引必须唯一。这等价于检查每个 mask 行中 True 的数量 == k。
        已在 test_exactly_k_missing_per_sample 中验证，此为补充确认。
        """
        for k in [2, 3, 4, 5]:
            _, mask = random_missing_k(sample_X, k=k, seed=999)
            # 每行 True 数量均等于 k，意味着没有重复缺失同一列
            assert np.all(mask.sum(axis=1) == k)

    def test_does_not_modify_original(self, sample_X: np.ndarray) -> None:
        """测试：不修改原始数组。"""
        original = sample_X.copy()
        _ = random_missing_k(sample_X, k=2, seed=7)
        np.testing.assert_array_equal(sample_X, original)


# ================================================================
# compute_feature_means 测试
# ================================================================

class TestComputeFeatureMeans:
    """compute_feature_means 函数的测试。"""

    def test_basic_computation(self, sample_X: np.ndarray) -> None:
        """测试：基本均值计算。"""
        means = compute_feature_means(sample_X)
        assert means.shape == (sample_X.shape[1],)
        np.testing.assert_array_almost_equal(means, sample_X.mean(axis=0))

    def test_only_uses_provided_data(self, sample_X_small: np.ndarray) -> None:
        """测试：仅基于提供的数据计算（逻辑验证）。"""
        train = sample_X_small[:3]  # 前 3 行作为 "训练集"
        means = compute_feature_means(train)

        # 应等于 train 的均值，而不是全部数据
        expected = train.mean(axis=0)
        np.testing.assert_array_almost_equal(means, expected)

        # 不应等于全部数据均值
        all_means = sample_X_small.mean(axis=0)
        assert not np.allclose(means, all_means), \
            "应仅基于提供的 X_train_raw 计算，不应包含额外数据"

    def test_with_nan_values(self) -> None:
        """测试：含 NaN 的数据（np.nanmean 自动忽略 NaN）。"""
        X = np.array([
            [1.0, 2.0, np.nan],
            [3.0, np.nan, 4.0],
            [5.0, 6.0, 7.0],
        ])
        means = compute_feature_means(X)
        expected = np.array([3.0, 4.0, 5.5])
        np.testing.assert_array_almost_equal(means, expected)

    def test_invalid_1d_input(self) -> None:
        """测试：一维输入抛出 ValueError。"""
        X_1d = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            compute_feature_means(X_1d)


# ================================================================
# mean_impute 测试
# ================================================================

class TestMeanImpute:
    """mean_impute 函数的测试。"""

    def test_no_nan_after_imputation(self, sample_X: np.ndarray) -> None:
        """测试：插补后人为缺失位置不存在 NaN。"""
        X_missing, missing_mask = random_missing_one(sample_X, seed=42)
        feature_means = compute_feature_means(sample_X)
        X_imputed = mean_impute(X_missing, missing_mask, feature_means)

        assert not np.isnan(X_imputed).any(), \
            "插补后不应存在任何人为缺失导致的 NaN"

    def test_missing_positions_filled_with_mean(self, sample_X: np.ndarray) -> None:
        """测试：缺失位置被正确填充为对应特征均值。"""
        feature_means = compute_feature_means(sample_X)
        X_missing, missing_mask = remove_feature(sample_X, feature_idx=3)
        X_imputed = mean_impute(X_missing, missing_mask, feature_means)

        # 第 3 列的所有值应等于 feature_means[3]
        np.testing.assert_array_almost_equal(
            X_imputed[:, 3],
            np.full(sample_X.shape[0], feature_means[3]),
        )

    def test_observed_positions_unchanged(self, sample_X: np.ndarray) -> None:
        """测试：观测到的位置保持原值不变。"""
        feature_means = compute_feature_means(sample_X)
        X_missing, missing_mask = remove_feature(sample_X, feature_idx=0)
        X_imputed = mean_impute(X_missing, missing_mask, feature_means)

        # 非缺失列的数值不应改变
        for j in range(1, sample_X.shape[1]):
            np.testing.assert_array_almost_equal(
                X_imputed[:, j],
                sample_X[:, j],
            )

    def test_does_not_modify_input(self, sample_X: np.ndarray) -> None:
        """测试：不修改输入数组。"""
        X_missing, missing_mask = random_missing_one(sample_X, seed=42)
        x_missing_copy = X_missing.copy()
        mask_copy = missing_mask.copy()

        feature_means = compute_feature_means(sample_X)
        _ = mean_impute(X_missing, missing_mask, feature_means)

        # 原数组不应被修改（NaN 仍然存在）
        assert np.isnan(X_missing).any(), \
            "原始 X_missing 应仍包含 NaN"
        np.testing.assert_array_equal(missing_mask, mask_copy)

    def test_shape_mismatch(self, sample_X: np.ndarray) -> None:
        """测试：X_missing 与 mask shape 不一致时抛出 ValueError。"""
        feature_means = compute_feature_means(sample_X)
        X_missing, _ = remove_feature(sample_X, feature_idx=0)

        # 创建 shape 不一致的 mask
        bad_mask = np.zeros((sample_X.shape[0] + 1, sample_X.shape[1]), dtype=bool)
        with pytest.raises(ValueError):
            mean_impute(X_missing, bad_mask, feature_means)

    def test_feature_means_dimension_mismatch(self, sample_X: np.ndarray) -> None:
        """测试：feature_means 维度不匹配时抛出 ValueError。"""
        X_missing, missing_mask = remove_feature(sample_X, feature_idx=0)

        # 错误长度的 feature_means
        bad_means = np.array([1.0, 2.0])  # 只 2 个，实际需要 7 个
        with pytest.raises(ValueError):
            mean_impute(X_missing, missing_mask, bad_means)

    def test_no_missing_returns_unchanged(self, sample_X: np.ndarray) -> None:
        """测试：无缺失时返回原始数据的副本。"""
        feature_means = compute_feature_means(sample_X)
        mask = np.zeros(sample_X.shape, dtype=bool)
        X_missing = sample_X.copy()

        X_imputed = mean_impute(X_missing, mask, feature_means)
        np.testing.assert_array_equal(X_imputed, sample_X)


# ================================================================
# save_missing_mask / load_missing_mask 测试
# ================================================================

class TestSaveLoadMask:
    """missing mask 保存与加载的测试。"""

    def test_roundtrip(self, sample_X: np.ndarray, tmp_path: Path) -> None:
        """测试：保存再加载后 mask 一致。"""
        _, mask = random_missing_one(sample_X, seed=42)
        filepath = tmp_path / "test_mask.npz"

        save_missing_mask(filepath, mask, sample_indices=np.arange(len(sample_X)))
        loaded_mask, loaded_indices = load_missing_mask(filepath)

        np.testing.assert_array_equal(loaded_mask, mask)
        np.testing.assert_array_equal(loaded_indices, np.arange(len(sample_X)))

    def test_load_nonexistent_file(self) -> None:
        """测试：加载不存在文件抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            load_missing_mask("nonexistent_file.npz")


# ================================================================
# 集成测试 — 完整插补流程
# ================================================================

class TestIntegration:
    """端到端插补流程集成测试。"""

    def test_full_pipeline_remove_feature(self, sample_X: np.ndarray) -> None:
        """完整流程：remove_feature → mean_impute → valid data。"""
        train_X = sample_X[:10]
        eval_X = sample_X[10:]

        # 仅从训练集计算均值
        means = compute_feature_means(train_X)

        # 对评价集移除特征
        X_missing, mask = remove_feature(eval_X, feature_idx=0)
        X_imputed = mean_impute(X_missing, mask, means)

        # 插补后无 NaN
        assert not np.isnan(X_imputed).any()
        # shape 不变
        assert X_imputed.shape == eval_X.shape
        # 第 0 列应全部等于 train 的 mean
        np.testing.assert_array_almost_equal(
            X_imputed[:, 0],
            np.full(eval_X.shape[0], means[0]),
        )

    def test_full_pipeline_random_one(self, sample_X: np.ndarray) -> None:
        """完整流程：random_missing_one → mean_impute → valid data。"""
        train_X = sample_X[:10]
        eval_X = sample_X[10:]

        means = compute_feature_means(train_X)
        X_missing, mask = random_missing_one(eval_X, seed=42)
        X_imputed = mean_impute(X_missing, mask, means)

        assert not np.isnan(X_imputed).any()
        assert X_imputed.shape == eval_X.shape

        # 每条样本恰好缺失 1 个特征
        assert np.all(mask.sum(axis=1) == 1)

    def test_seed_reproducibility_full_pipeline(self, sample_X: np.ndarray) -> None:
        """测试：相同 seed 下整个流程完全可复现。"""
        run1_mask = random_missing_one(sample_X, seed=42)[1]
        run2_mask = random_missing_one(sample_X, seed=42)[1]
        np.testing.assert_array_equal(run1_mask, run2_mask)


# ================================================================
# 主程序入口
# ================================================================

if __name__ == "__main__":
    # 不使用 pytest 时也能直接运行
    import pytest
    sys.exit(pytest.main([str(__file__), "-v", "--tb=short"]))
