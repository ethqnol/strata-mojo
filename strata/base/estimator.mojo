from ..core.matrix import Matrix
from ..core.dataset import Dataset


trait Estimator(Copyable, Deinitable, Movable):
    """Base marker trait for all Strata estimators."""

    pass


trait Transformer(Estimator):
    """Interface for data preprocessing transformers."""

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        ...

    def transform[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> Matrix[in_dtype]:
        ...

    def fit_transform[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> Matrix[in_dtype]:
        ...


trait Regressor(Estimator):
    """Interface for supervised regression models."""

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        ...

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Scalar[feat_dtype]]:
        ...


trait Classifier(Estimator):
    """Interface for supervised classification models."""

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        ...

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Int]:
        ...

    def predict_proba[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> Matrix[feat_dtype]:
        ...


trait Clusterer(Estimator):
    """Interface for unsupervised clustering algorithms."""

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        ...

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        ...

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        ...


trait OutlierDetector(Estimator):
    """Interface for unsupervised outlier and anomaly detectors.

    `predict` labels inliers `+1` and outliers `-1`. `score_samples` is higher
    for more normal samples, and `decision_function` is negative for outliers.
    """

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Fits the detector on unlabeled training data `X`."""
        ...

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Labels each sample as an inlier (+1) or an outlier (-1)."""
        ...

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fits on `X`, then labels each training sample as +1 or -1."""
        ...

    def score_samples[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> List[Float64]:
        """Returns a normality score per sample; lower is more anomalous."""
        ...

    def decision_function[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> List[Float64]:
        """Returns the thresholded score per sample; negative means outlier."""
        ...


def fit[
    R: Regressor, feat_dtype: DType, target_dtype: DType
](mut model: R, dataset: Dataset[feat_dtype, target_dtype]) raises:
    """Fits a Regressor using a Dataset container."""
    model.fit[feat_dtype, target_dtype](dataset.records, dataset.targets)


def fit[
    C: Classifier, feat_dtype: DType, target_dtype: DType
](mut model: C, dataset: Dataset[feat_dtype, target_dtype]) raises:
    """Fits a Classifier using a Dataset container."""
    model.fit[feat_dtype, target_dtype](dataset.records, dataset.targets)


def fit[
    T: Transformer, feat_dtype: DType, target_dtype: DType
](mut model: T, dataset: Dataset[feat_dtype, target_dtype]) raises:
    """Fits a Transformer on dataset records."""
    model.fit[feat_dtype](dataset.records)


def fit[
    K: Clusterer, feat_dtype: DType, target_dtype: DType
](mut model: K, dataset: Dataset[feat_dtype, target_dtype]) raises:
    """Fits a Clusterer on dataset records."""
    model.fit[feat_dtype](dataset.records)


def fit[
    O: OutlierDetector, feat_dtype: DType, target_dtype: DType
](mut model: O, dataset: Dataset[feat_dtype, target_dtype]) raises:
    """Fits an OutlierDetector on dataset records, ignoring targets."""
    model.fit[feat_dtype](dataset.records)


def predict[
    R: Regressor, feat_dtype: DType, target_dtype: DType
](model: R, dataset: Dataset[feat_dtype, target_dtype]) raises -> List[
    Scalar[feat_dtype]
]:
    """Predicts regression targets for a Dataset container."""
    return model.predict[feat_dtype](dataset.records)


def predict[
    C: Classifier, feat_dtype: DType, target_dtype: DType
](model: C, dataset: Dataset[feat_dtype, target_dtype]) raises -> List[Int]:
    """Predicts classification labels for a Dataset container."""
    return model.predict[feat_dtype](dataset.records)


def predict_proba[
    C: Classifier, feat_dtype: DType, target_dtype: DType
](model: C, dataset: Dataset[feat_dtype, target_dtype]) raises -> Matrix[
    feat_dtype
]:
    """Predicts class probabilities for a Dataset container."""
    return model.predict_proba[feat_dtype](dataset.records)


def predict[
    K: Clusterer, feat_dtype: DType, target_dtype: DType
](model: K, dataset: Dataset[feat_dtype, target_dtype]) raises -> List[Int]:
    """Predicts cluster assignments for a Dataset container."""
    return model.predict[feat_dtype](dataset.records)


def predict[
    O: OutlierDetector, feat_dtype: DType, target_dtype: DType
](model: O, dataset: Dataset[feat_dtype, target_dtype]) raises -> List[Int]:
    """Predicts inlier (+1) / outlier (-1) labels for a Dataset container."""
    return model.predict[feat_dtype](dataset.records)


def transform[
    T: Transformer, feat_dtype: DType, target_dtype: DType
](model: T, dataset: Dataset[feat_dtype, target_dtype]) raises -> Dataset[
    feat_dtype, target_dtype
]:
    """Transforms dataset records and returns a new Dataset preserving labels and names.
    """
    var transformed_records = model.transform[feat_dtype](dataset.records)
    var out_feature_names = dataset.feature_names.copy()
    if len(out_feature_names) != transformed_records.cols:
        out_feature_names = List[String]()
    return Dataset[feat_dtype, target_dtype](
        transformed_records^,
        dataset.targets.copy(),
        out_feature_names^,
        dataset.target_names.copy(),
    )


def fit_transform[
    T: Transformer, feat_dtype: DType, target_dtype: DType
](mut model: T, dataset: Dataset[feat_dtype, target_dtype]) raises -> Dataset[
    feat_dtype, target_dtype
]:
    """Fits transformer and transforms dataset records in place."""
    var transformed_records = model.fit_transform[feat_dtype](dataset.records)
    var out_feature_names = dataset.feature_names.copy()
    if len(out_feature_names) != transformed_records.cols:
        out_feature_names = List[String]()
    return Dataset[feat_dtype, target_dtype](
        transformed_records^,
        dataset.targets.copy(),
        out_feature_names^,
        dataset.target_names.copy(),
    )
