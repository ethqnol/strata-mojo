#!/usr/bin/env python3
"""
Automated Documentation Generator for Strata.

Parses all Mojo source files across `strata/`, extracts docstrings, signatures, and traits,
and generates dedicated Starlight Reference Markdown pages and metadata for each struct/trait/function.
"""

import json
import os
import re
import textwrap
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
STRATA_DIR = ROOT_DIR / "strata"
WEBSITE_DIR = ROOT_DIR / "website"
CONTENT_DIR = WEBSITE_DIR / "src" / "content" / "docs"
REF_DIR = CONTENT_DIR / "reference"
SITE_META_FILE = WEBSITE_DIR / "src" / "data" / "site-meta.json"
DOCS_BASE_URL = "https://strata-ml.dev"
GITHUB_BLOB_BASE = "https://github.com/ethqnol/strata-mojo/blob/main"


def resolve_and_sync_version() -> str:
    """Resolve package version from STRATA_VERSION env var or pixi.toml and sync docs/README."""
    pixi_file = ROOT_DIR / "pixi.toml"
    pixi_text = pixi_file.read_text(encoding="utf-8") if pixi_file.exists() else ""

    env_version = os.environ.get("STRATA_VERSION", "").strip().lstrip("v")
    if env_version:
        version = env_version
        if pixi_text:
            updated_pixi = re.sub(
                r'^(version\s*=\s*")[^"]+(")',
                rf"\g<1>{version}\2",
                pixi_text,
                count=1,
                flags=re.MULTILINE,
            )
            if updated_pixi != pixi_text:
                pixi_file.write_text(updated_pixi, encoding="utf-8")
    else:
        m = re.search(r'^version\s*=\s*"([^"]+)"', pixi_text, flags=re.MULTILINE)
        version = m.group(1) if m else "0.2.1"

    for md_path in (ROOT_DIR / "README.md", CONTENT_DIR / "tutorials" / "quickstart.md"):
        if md_path.exists():
            text = md_path.read_text(encoding="utf-8")
            updated = re.sub(r'strata\s*=\s*">=[0-9]+\.[0-9]+\.[0-9]+"', f'strata = ">={version}"', text)
            if updated != text:
                md_path.write_text(updated, encoding="utf-8")

    return version

MODULE_METADATA = {
    "core": {
        "title": "Core Matrix & Linear Algebra",
        "description": "Fundamental 2D dense Matrix, MatrixView, CSRMatrix, CSCMatrix sparse representations, Dataset containers, and hardware-accelerated BLAS/LAPACK solvers.",
        "files": [
            "core/matrix.mojo",
            "core/view.mojo",
            "core/csr_matrix.mojo",
            "core/csc_matrix.mojo",
            "core/sparse.mojo",
            "core/sparse_ops.mojo",
            "core/dataset.mojo",
            "core/linalg.mojo",
            "core/interop.mojo",
        ]
    },
    "preprocessing": {
        "title": "Feature Preprocessing",
        "description": "StandardScaler, MinMaxScaler, RobustScaler, Normalizer, Binarizer, OneHotEncoder, OrdinalEncoder, LabelEncoder, SimpleImputer, and PolynomialFeatures with streaming SIMD statistics.",
        "files": [
            "preprocessing/scaler.mojo",
            "preprocessing/normalizer.mojo",
            "preprocessing/binarizer.mojo",
            "preprocessing/encoders.mojo",
            "preprocessing/imputer.mojo",
            "preprocessing/polynomial.mojo",
        ]
    },
    "linear_model": {
        "title": "Linear & Generalized Linear Models",
        "description": "LinearRegression via OLS SVD, Ridge Regression via L2 regularization, and LogisticRegression with L-BFGS and SGD optimizers.",
        "files": [
            "linear_model/linear_regression.mojo",
            "linear_model/ridge.mojo",
            "linear_model/lasso.mojo",
            "linear_model/elastic_net.mojo",
            "linear_model/logistic_regression.mojo",
            "linear_model/sgd_regressor.mojo",
            "linear_model/sgd_classifier.mojo",
        ]
    },
    "svm": {
        "title": "Support Vector Machines",
        "description": "Linear and kernel Support Vector Classification (LinearSVC, SVC) and Regression (LinearSVR, SVR) with dual coordinate descent, Sequential Minimal Optimization (SMO), and kernel evaluation routines (Linear, RBF, Polynomial, Sigmoid).",
        "files": [
            "svm/linear_svc.mojo",
            "svm/linear_svr.mojo",
            "svm/svc.mojo",
            "svm/svr.mojo",
        ]
    },
    "tree": {
        "title": "Decision Trees",
        "description": "Fast recursive classification (Gini, Entropy, Log-Loss) and regression (MSE, Friedman MSE, MAE) trees with streaming histogram split calculations.",
        "files": [
            "tree/tree.mojo",
            "tree/criterion.mojo",
            "tree/splitter.mojo",
            "tree/classifier.mojo",
            "tree/regressor.mojo",
        ]
    },
    "ensemble": {
        "title": "Ensemble Methods",
        "description": "Random Forest Regressors/Classifiers with bootstrap aggregation, BaggingClassifier & BaggingRegressor meta-estimators over any base estimator, and Histogram-based Gradient Tree Boosting (HistGradientBoostingRegressor & HistGradientBoostingClassifier) with fast binning and regularized leaf steps.",
        "files": [
            "ensemble/forest.mojo",
            "ensemble/hist_gradient_boosting_regressor.mojo",
            "ensemble/hist_gradient_boosting_classifier.mojo",
            "ensemble/bagging.mojo",
            "ensemble/voting.mojo",
        ]
    },
    "naive_bayes": {
        "title": "Naive Bayes Classifiers",
        "description": "GaussianNB for continuous features, MultinomialNB for discrete counts, BernoulliNB for multivariate binary/boolean features, ComplementNB for imbalanced text classification, and CategoricalNB for integer-coded categorical features.",
        "files": [
            "naive_bayes/gaussian.mojo",
            "naive_bayes/multinomial.mojo",
            "naive_bayes/bernoulli.mojo",
            "naive_bayes/complement.mojo",
            "naive_bayes/categorical.mojo",
        ]
    },
    "compose": {
        "title": "Composite Feature Pipelines",
        "description": "ColumnTransformer for routing heterogeneous feature column subsets to distinct transformers and horizontal concatenation.",
        "files": [
            "compose/column_transformer.mojo",
        ]
    },
    "cluster": {
        "title": "Clustering Algorithms",
        "description": "Geometric partitioning K-Means with k-means++ initialization, streaming MiniBatchKMeans, categorical KModes clustering, and non-parametric density-based DBSCAN and OPTICS spatial clustering.",
        "files": [
            "cluster/kmeans.mojo",
            "cluster/minibatch_kmeans.mojo",
            "cluster/dbscan.mojo",
            "cluster/kmodes.mojo",
            "cluster/optics.mojo",
        ]
    },
    "mixture": {
        "title": "Gaussian Mixture Models",
        "description": "Probabilistic density estimation and soft clustering via Expectation-Maximization (GaussianMixture with full, tied, diag, and spherical covariances).",
        "files": [
            "mixture/gaussian_mixture.mojo",
        ]
    },
    "decomposition": {
        "title": "Matrix Decomposition & Dimensionality Reduction",
        "description": "Principal Component Analysis (PCA) via exact SVD and TruncatedSVD with dense and sparse SpMM linear projection.",
        "files": [
            "decomposition/pca.mojo",
            "decomposition/truncated_svd.mojo",
        ]
    },
    "neighbors": {
        "title": "Nearest Neighbors",
        "description": "Distance metrics (Euclidean, Manhattan, Chebyshev, Minkowski, Cosine), nearest neighbors search, and k-NN classification and regression.",
        "files": [
            "neighbors/distance.mojo",
            "neighbors/base.mojo",
            "neighbors/classification.mojo",
            "neighbors/regression.mojo",
            "neighbors/kd_tree.mojo",
        ]
    },
    "model_selection": {
        "title": "Model Selection & Validation",
        "description": "Cross-validation splitters (K-Fold, Stratified, TimeSeries, Shuffle), cross_val_score, cross_validate, and Grid/Randomized hyperparameter search.",
        "files": [
            "model_selection/split.mojo",
            "model_selection/subsampling.mojo",
            "model_selection/kfold.mojo",
            "model_selection/stratified_kfold.mojo",
            "model_selection/time_series_split.mojo",
            "model_selection/shuffle_split.mojo",
            "model_selection/stratified_shuffle_split.mojo",
            "model_selection/validation.mojo",
            "model_selection/grid_search.mojo",
            "model_selection/randomized_search.mojo",
        ]
    },
    "metrics": {
        "title": "Evaluation Metrics",
        "description": "Regression metrics (MSE, RMSE, MAE, R²), classification metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, Log Loss, ROC AUC), and clustering metrics (Silhouette Score).",
        "files": [
            "metrics/regression.mojo",
            "metrics/classification.mojo",
            "metrics/cluster.mojo",
        ]
    },
    "base": {
        "title": "Base Traits & Pipelines",
        "description": "Unified estimator traits (Transformer, Regressor, Classifier, Clusterer) and sequential Pipeline composition wrappers.",
        "files": [
            "base/estimator.mojo",
            "base/pipeline.mojo",
        ]
    },
    "utils": {
        "title": "Utilities & Random",
        "description": "64-bit SplitMix64 PRNG with Lemire unbiased sampling, mathematical activations (softmax, sigmoid, log_sum_exp), and validation helpers.",
        "files": [
            "utils/random.mojo",
            "utils/math.mojo",
            "utils/validation.mojo",
            "exceptions/errors.mojo",
        ]
    },
    "io": {
        "title": "Model Persistence & Serialization",
        "description": "Zero-copy, endian-safe binary serialization engine (dump, load, dumps, loads) for fitted estimators, transformers, trees, and ensembles.",
        "files": [
            "io/serializer.mojo",
        ]
    }
}


def clean_docstring(doc: str) -> str:
    """Cleans indentation, unescapes double backslashes for LaTeX formulas, and trims whitespace."""
    if not doc:
        return ""
    doc = doc.replace("\\\\", "\\")
    lines = doc.strip().split("\n")
    cleaned = [line.rstrip() for line in lines]
    return "\n".join(cleaned)


def split_args_safe(args_str: str) -> list:
    """Splits an argument string by comma while respecting nested brackets [], (), {}."""
    items = []
    current = []
    depth = 0
    for char in args_str:
        if char in "([{<":
            depth += 1
            current.append(char)
        elif char in ")]}>":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            item = "".join(current).strip()
            if item:
                items.append(item)
            current = []
        else:
            current.append(char)
    last_item = "".join(current).strip()
    if last_item:
        items.append(last_item)
    return items


def format_mojo_signature(
    prefix: str,
    type_params: str = "",
    args: str = "",
    returns: str = "",
    max_len: int = 76,
) -> str:
    """Format a Mojo signature onto one line or clean indented multiline form."""
    tparams_single = f"[{type_params}]" if type_params else ""
    ret_str = f" -> {returns}" if returns else ""
    single = f"{prefix}{tparams_single}({args}){ret_str}"
    if len(single) <= max_len and "\n" not in single:
        return single

    if type_params and len(type_params) > 48:
        tp_items = split_args_safe(type_params)
        tp_block = "[\n" + ",\n".join(f"    {tp}" for tp in tp_items) + ",\n]"
    else:
        tp_block = tparams_single

    arg_items = split_args_safe(args) if args else []
    if not arg_items:
        return f"{prefix}{tp_block}(){ret_str}"

    if len(arg_items) == 1 and len(f"{prefix}{tp_block}({arg_items[0]}){ret_str}") <= max_len:
        return f"{prefix}{tp_block}({arg_items[0]}){ret_str}"

    args_block = "(\n" + ",\n".join(f"    {a}" for a in arg_items) + ",\n)"
    return f"{prefix}{tp_block}{args_block}{ret_str}"


_STANDARD_METHOD_SUMMARIES = {
    "partial_fit": "Incrementally update the estimator on a mini-batch of samples.",
    "predict_proba": "Predict class probability estimates for input samples.",
    "fit_predict": "Fit the estimator to `X` and return predicted cluster labels.",
    "fit_transform": "Fit the estimator to `X` and return the transformed output.",
    "score": "Compute the estimator objective score on `X`.",
    "write_to": "Format a human-readable string representation to a writer.",
    "num_rows": "Return the number of rows.",
    "num_cols": "Return the number of columns.",
    "num_elements": "Return the total number of elements (`rows * cols`).",
    "shape": "Return the `(rows, cols)` dimensions tuple.",
    "nnz": "Return the number of stored non-zero entries.",
    "empty": "Create an empty sparse matrix of the given dimensions.",
    "from_dense": "Construct a sparse matrix from a dense `Matrix`.",
    "to_dense": "Convert the sparse matrix to a dense `Matrix`.",
    "to_csr": "Convert to Compressed Sparse Row (`CSRMatrix`) format.",
    "to_csc": "Convert to Compressed Sparse Column (`CSCMatrix`) format.",
    "from_scipy": "Construct from a `scipy.sparse` matrix.",
    "to_scipy": "Convert to a `scipy.sparse` matrix.",
    "from_numpy": "Construct from a 2D NumPy `ndarray`.",
    "to_numpy": "Convert to a 2D NumPy `ndarray`.",
    "dot": "Compute matrix multiplication with another matrix.",
    "dot_vec": "Compute matrix-vector product.",
    "dot_dense": "Compute sparse-dense matrix multiplication.",
    "dot_sparse": "Compute sparse-sparse matrix multiplication.",
    "slice_rows": "Return a non-owning view of a row range.",
    "slice_cols": "Return a non-owning view of a column range.",
    "slice_2d": "Return a non-owning 2D sub-matrix view.",
    "n_samples": "Return the number of samples in the dataset.",
    "n_features": "Return the number of features in the dataset.",
    "split_with_ratio": "Split the dataset into train and test partitions by ratio.",
    "view": "Return a non-owning `MatrixView` over the matrix buffer.",
    "row": "Return a non-owning view of a single row.",
    "col": "Return a non-owning view of a single column.",
    "transpose": "Return the transposed matrix.",
    "mean_along_axis_0": "Compute the column-wise arithmetic mean.",
    "std_along_axis_0": "Compute the column-wise standard deviation.",
    "to_matrix": "Materialize the view into an owning dense `Matrix`.",
    "from_file": "Read binary contents from disk into a `BufferReader`.",
    "get_bytes": "Return the serialized byte buffer.",
    "save_to_file": "Write the serialized byte buffer to a file on disk.",
    "next_u64": "Generate the next 64-bit unsigned pseudo-random integer.",
}

_BUFFER_TYPE_LABELS = {
    "byte": "a single byte",
    "bool": "a boolean value",
    "int": "an integer",
    "float64": "a 64-bit float",
    "float32": "a 32-bit float",
    "string": "a length-prefixed UTF-8 string",
    "int_list": "a list of integers",
    "float64_list": "a list of 64-bit floats",
    "float_list": "a list of floating-point scalars",
    "matrix": "a dense `Matrix`",
}


def _infer_method_summary(symbol_name: str, traits_str: str, m_name: str, m_ret: str) -> str:
    """Provide a fallback summary for undocumented public methods."""
    traits = {t.strip() for t in traits_str.split(",") if t.strip()}
    if m_name == "fit":
        if "Classifier" in traits or "Classifier" in symbol_name:
            return "Fit the classifier to training data `(X, y)`."
        if "Regressor" in traits or "Regressor" in symbol_name:
            return "Fit the regressor to training data `(X, y)`."
        if "Transformer" in traits:
            return "Compute fitted parameters from input matrix `X`."
        if "Clusterer" in traits:
            return "Fit cluster assignments and parameters to input matrix `X`."
        return "Fit the estimator to the provided input data."
    if m_name == "predict":
        if "Classifier" in traits or "Classifier" in symbol_name:
            return "Predict class labels for input samples."
        if "Regressor" in traits or "Regressor" in symbol_name:
            return "Predict continuous target values for input samples."
        if "Clusterer" in traits:
            return "Assign each input sample to its closest cluster."
        return "Generate predictions for input samples."
    if m_name == "transform":
        if "Clusterer" in traits:
            return "Transform `X` into the cluster-distance space."
        return "Transform input features using the fitted parameters."
    if m_name in _STANDARD_METHOD_SUMMARIES:
        return _STANDARD_METHOD_SUMMARIES[m_name]
    if m_name.startswith("read_"):
        kind = _BUFFER_TYPE_LABELS.get(m_name[5:], m_name[5:].replace("_", " "))
        return f"Read {kind} from the buffer."
    if m_name.startswith("write_"):
        kind = _BUFFER_TYPE_LABELS.get(m_name[6:], m_name[6:].replace("_", " "))
        return f"Write {kind} to the buffer."
    return f"Execute `{symbol_name}.{m_name}`."



def parse_docstring_sections(doc: str):
    """Parses NumPy, Sphinx, and Google style docstrings into structured sections."""
    sections = {
        "summary": "",
        "details": "",
        "parameters": [],
        "args": [],
        "attributes": [],
        "returns": "",
        "examples": ""
    }
    if not doc:
        return sections

    lines = doc.strip().split("\n")
    current_section = "summary"
    param_name = ""
    param_type = ""
    param_desc = []
    summary_lines = []
    detail_lines = []

    def save_current_item():
        nonlocal param_name, param_type, param_desc
        if param_name and current_section in ("parameters", "args", "attributes"):
            target_list = sections[current_section]
            target_list.append({
                "name": param_name,
                "type": param_type,
                "description": " ".join(param_desc).strip()
            })
            param_name = ""
            param_type = ""
            param_desc = []

    i = 0
    while i < len(lines):
        raw_line = lines[i]
        line = raw_line.strip()

        header_match = re.match(r"^(Parameters|Args|Arguments|Fitted Attributes|Attributes|Returns|Return|Raises|Examples?)\s*:?$", line, re.IGNORECASE)
        has_underline = i + 1 < len(lines) and lines[i + 1].strip().startswith("---")

        if header_match or has_underline:
            save_current_item()

            sec_name = (header_match.group(1) if header_match else line).lower()
            if has_underline:
                i += 2
            else:
                i += 1

            if sec_name == "parameters":
                current_section = "parameters"
            elif sec_name in ("args", "arguments"):
                current_section = "args"
            elif sec_name in ("attributes", "fitted attributes"):
                current_section = "attributes"
            elif sec_name in ("returns", "return"):
                current_section = "returns"
            elif sec_name in ("examples", "example"):
                current_section = "examples"
            elif sec_name in ("raises",):
                current_section = "raises"
            continue

        if current_section == "summary":
            if not line and summary_lines:
                current_section = "details"
            elif line:
                summary_lines.append(line)
        elif current_section == "details":
            if line:
                detail_lines.append(line)
        elif current_section in ("parameters", "args", "attributes"):
            param_match = re.match(r"^([a-zA-Z0-9_]+)(?:\s*\(([^)]+)\))?\s*:\s*(.*)$", line)
            if param_match:
                save_current_item()
                param_name = param_match.group(1)
                explicit_type = param_match.group(2)
                rest = param_match.group(3).strip()

                if explicit_type:
                    param_type = explicit_type.strip()
                    param_desc = [rest] if rest else []
                else:
                    is_type_token = re.match(r"^[A-Za-z0-9_]+(?:\[[A-Za-z0-9_, ]+\])?$", rest)
                    if is_type_token and rest not in ("Whether", "The", "If", "A", "An", "Default", "Number", "Fraction", "Proportion", "Strategy", "Impurity", "Split", "Solver", "Regularization", "Maximum", "Minimum"):
                        param_type = rest
                        param_desc = []
                    else:
                        param_type = ""
                        param_desc = [rest] if rest else []
            elif param_name and line:
                param_desc.append(line)

        elif current_section == "returns":
            if line:
                sections["returns"] += (" " if sections["returns"] else "") + line
        elif current_section == "examples":
            sections["examples"] += "\n" + raw_line

        i += 1

    save_current_item()

    sections["summary"] = " ".join(summary_lines).strip()
    sections["details"] = "\n".join(detail_lines).strip()
    sections["returns"] = sections["returns"].strip()
    sections["examples"] = sections["examples"].strip()
    return sections


def extract_mojo_symbols(filepath: Path):
    """Extracts structs, traits, functions, methods, and docstrings from a Mojo source file."""
    if not filepath.exists():
        return []

    content = filepath.read_text(encoding="utf-8")
    symbols = []

    type_pattern = re.compile(
        r'^(struct|trait)\s+([A-Za-z0-9_]+)(?:\[([\s\S]*?)\])?(?:\s*\(([\s\S]*?)\))?\s*:(?:\s*\n\s*"""([\s\S]*?)""")?',
        re.MULTILINE
    )

    fn_pattern = re.compile(
        r'(?:def|fn)\s+([A-Za-z0-9_]+)(?:\[([^\]]*)\])?\s*\((.*?)\)(?:\s*(?:raises\s*)?(?:->\s*([^{:]+?))?)?(?:\s*raises)?\s*:\s*(?:"""(.*?)""")?',
        re.DOTALL
    )

    type_spans = []

    for match in type_pattern.finditer(content):
        kind = match.group(1) # "struct" or "trait"
        name = match.group(2)
        raw_params = match.group(3) or ""
        raw_traits = match.group(4) or ""
        doc = match.group(5) or ""

        params_clean = " ".join([p.strip() for p in raw_params.split("\n") if p.strip()]).rstrip(", ")
        traits_clean = " ".join([t.strip() for t in raw_traits.split("\n") if t.strip()]).rstrip(", ")
        parsed_doc = parse_docstring_sections(clean_docstring(doc))

        type_start = match.end()
        nl = content.find("\n", type_start)
        pos = nl + 1 if nl != -1 else len(content)
        top_decl_re = re.compile(r"^(?:struct|trait|def|fn|comptime|alias|from|import|@)\b")
        while pos < len(content):
            next_nl = content.find("\n", pos)
            if next_nl == -1:
                line = content[pos:]
                line_end = len(content)
            else:
                line = content[pos:next_nl]
                line_end = next_nl + 1
            if line and not line[0].isspace() and top_decl_re.match(line):
                break
            pos = line_end
        type_end = pos
        type_spans.append((match.start(), type_end))
        type_body = content[type_start:type_end]

        constructors = []
        methods = []
        for fn_match in fn_pattern.finditer(type_body):
            fn_name = fn_match.group(1)
            raw_fn_params = fn_match.group(2) or ""
            raw_fn_args = fn_match.group(3) or ""
            raw_fn_ret = fn_match.group(4) or ""
            fn_doc = fn_match.group(5) or ""

            if fn_name == "__init__":
                if "copy: Self" in raw_fn_args or "move: Self" in raw_fn_args:
                    continue
                fn_params_clean = " ".join([p.strip() for p in raw_fn_params.split("\n") if p.strip()]).rstrip(", ")
                fn_args_clean = " ".join([a.strip() for a in raw_fn_args.split("\n") if a.strip()]).rstrip(", ")
                fn_parsed_doc = parse_docstring_sections(clean_docstring(fn_doc))
                constructors.append({
                    "name": "__init__",
                    "type_params": fn_params_clean,
                    "args": fn_args_clean,
                    "docstring": clean_docstring(fn_doc),
                    "parsed_doc": fn_parsed_doc,
                })
                continue

            if fn_name.startswith("_"):
                continue

            fn_params_clean = " ".join([p.strip() for p in raw_fn_params.split("\n") if p.strip()]).rstrip(", ")
            fn_args_clean = " ".join([a.strip() for a in raw_fn_args.split("\n") if a.strip()]).rstrip(", ")
            fn_ret_clean = " ".join([r.strip() for r in raw_fn_ret.split("\n") if r.strip()]).replace("raises", "").strip()
            fn_parsed_doc = parse_docstring_sections(clean_docstring(fn_doc))

            methods.append({
                "name": fn_name,
                "type_params": fn_params_clean,
                "args": fn_args_clean,
                "returns": fn_ret_clean,
                "docstring": clean_docstring(fn_doc),
                "parsed_doc": fn_parsed_doc
            })

        # Enrich with polymorphic Dataset trait overloads
        trait_tokens = [t.strip() for t in traits_clean.split(",") if t.strip()]
        existing_signatures = set((m["name"], "dataset" in m["args"]) for m in methods)

        if "Classifier" in trait_tokens:
            if ("fit", True) not in existing_signatures:
                methods.append({
                    "name": "fit",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "mut self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "",
                    "docstring": "Fits the classifier using a unified Dataset container.",
                    "parsed_doc": {"summary": "Fits the classifier using a unified Dataset container.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature matrix and target labels. (Can be supplied alternatively in place of (X, y))"}], "returns": "", "details": "", "attributes": [], "examples": ""}
                })
            if ("predict", True) not in existing_signatures:
                methods.append({
                    "name": "predict",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "List[Int]",
                    "docstring": "Predicts class labels for a Dataset container.",
                    "parsed_doc": {"summary": "Predicts class labels for a Dataset container.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature records."}], "returns": "List[Int] of discrete predicted class labels.", "details": "", "attributes": [], "examples": ""}
                })
            if ("predict_proba", True) not in existing_signatures:
                methods.append({
                    "name": "predict_proba",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "Matrix[feat_dtype]",
                    "docstring": "Predicts class probability distributions for a Dataset container.",
                    "parsed_doc": {"summary": "Predicts class probability distributions for a Dataset container.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature records."}], "returns": "Matrix[feat_dtype] of predicted class probabilities.", "details": "", "attributes": [], "examples": ""}
                })

        elif "Regressor" in trait_tokens:
            if ("fit", True) not in existing_signatures:
                methods.append({
                    "name": "fit",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "mut self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "",
                    "docstring": "Fits the regressor using a unified Dataset container.",
                    "parsed_doc": {"summary": "Fits the regressor using a unified Dataset container.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature matrix and targets. (Can be supplied alternatively in place of (X, y))"}], "returns": "", "details": "", "attributes": [], "examples": ""}
                })
            if ("predict", True) not in existing_signatures:
                methods.append({
                    "name": "predict",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "List[Scalar[feat_dtype]]",
                    "docstring": "Predicts continuous targets for a Dataset container.",
                    "parsed_doc": {"summary": "Predicts continuous targets for a Dataset container.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature records."}], "returns": "List[Scalar[feat_dtype]] of predicted values.", "details": "", "attributes": [], "examples": ""}
                })

        elif "Transformer" in trait_tokens:
            if ("fit", True) not in existing_signatures:
                methods.append({
                    "name": "fit",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "mut self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "",
                    "docstring": "Fits the transformer on Dataset feature records.",
                    "parsed_doc": {"summary": "Fits the transformer on Dataset feature records.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature records. (Can be supplied alternatively in place of X)"}], "returns": "", "details": "", "attributes": [], "examples": ""}
                })
            if ("transform", True) not in existing_signatures:
                methods.append({
                    "name": "transform",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "Dataset[feat_dtype, target_dtype]",
                    "docstring": "Transforms dataset records, preserving column names and target metadata.",
                    "parsed_doc": {"summary": "Transforms dataset records, preserving column names and target metadata.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container to transform."}], "returns": "Dataset[feat_dtype, target_dtype] with transformed feature records.", "details": "", "attributes": [], "examples": ""}
                })
            if ("fit_transform", True) not in existing_signatures:
                methods.append({
                    "name": "fit_transform",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "mut self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "Dataset[feat_dtype, target_dtype]",
                    "docstring": "Fits transformer and transforms dataset records.",
                    "parsed_doc": {"summary": "Fits transformer and transforms dataset records.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container to fit and transform."}], "returns": "Dataset[feat_dtype, target_dtype] with transformed feature records.", "details": "", "attributes": [], "examples": ""}
                })

        elif "Clusterer" in trait_tokens:
            if ("fit", True) not in existing_signatures:
                methods.append({
                    "name": "fit",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "mut self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "",
                    "docstring": "Fits cluster centroids on Dataset feature records.",
                    "parsed_doc": {"summary": "Fits cluster centroids on Dataset feature records.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature records."}], "returns": "", "details": "", "attributes": [], "examples": ""}
                })
            if ("predict", True) not in existing_signatures:
                methods.append({
                    "name": "predict",
                    "type_params": "feat_dtype: DType, target_dtype: DType",
                    "args": "self, dataset: Dataset[feat_dtype, target_dtype]",
                    "returns": "List[Int]",
                    "docstring": "Predicts closest cluster assignments for a Dataset container.",
                    "parsed_doc": {"summary": "Predicts closest cluster assignments for a Dataset container.", "parameters": [{"name": "dataset", "type": "Dataset[feat_dtype, target_dtype]", "description": "**[Overloaded Alternative: Dataset Input]** Unified dataset container holding feature records."}], "returns": "List[Int] of predicted cluster indices.", "details": "", "attributes": [], "examples": ""}
                })

        if not name.startswith("_"):
            symbols.append({
                "kind": kind,
                "name": name,
                "type_params": params_clean,
                "traits": traits_clean,
                "docstring": clean_docstring(doc),
                "parsed_doc": parsed_doc,
                "constructors": constructors,
                "methods": methods,
                "file": str(filepath.relative_to(ROOT_DIR))
            })


    # Global standalone functions (strictly outside any struct/trait body)
    top_fn_pattern = re.compile(
        r'^(?:def|fn)\s+([A-Za-z0-9_]+)(?:\[([^\]]*)\])?\s*\((.*?)\)(?:\s*(?:raises\s*)?->\s*([^{:]+?))?(?:\s*raises)?\s*:\s*(?:"""(.*?)""")?',
        re.MULTILINE | re.DOTALL
    )

    for fn_match in top_fn_pattern.finditer(content):
        fn_pos = fn_match.start()
        if any(start <= fn_pos < end for start, end in type_spans):
            continue

        fn_name = fn_match.group(1)
        if fn_name.startswith("_"):
            continue

        raw_fn_params = fn_match.group(2) or ""
        raw_fn_args = fn_match.group(3) or ""
        raw_fn_ret = fn_match.group(4) or ""
        fn_doc = fn_match.group(5) or ""

        fn_params_clean = " ".join([p.strip() for p in raw_fn_params.split("\n") if p.strip()]).rstrip(", ")
        fn_args_clean = " ".join([a.strip() for a in raw_fn_args.split("\n") if a.strip()]).rstrip(", ")
        fn_ret_clean = " ".join([r.strip() for r in raw_fn_ret.split("\n") if r.strip()])
        fn_parsed_doc = parse_docstring_sections(clean_docstring(fn_doc))

        symbols.append({
            "kind": "function",
            "name": fn_name,
            "type_params": fn_params_clean,
            "args": fn_args_clean,
            "returns": fn_ret_clean,
            "docstring": clean_docstring(fn_doc),
            "parsed_doc": fn_parsed_doc,
            "file": str(filepath.relative_to(ROOT_DIR))
        })

    return symbols


def format_examples_markdown(examples: str) -> list:
    """Formats docstring examples into clean markdown code blocks without nested fences."""
    if not examples or not examples.strip():
        return []

    lines = [l for l in textwrap.dedent(examples).strip().split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return []

    if lines[0].strip().startswith("```"):
        lines.pop(0)
    if lines and lines[-1].strip().startswith("```"):
        lines.pop()

    cleaned_code = textwrap.dedent("\n".join(lines)).strip()
    if not cleaned_code:
        return []

    return [
        "## Example",
        "",
        "```mojo",
        cleaned_code,
        "```",
        ""
    ]


def _frontmatter_yaml(fields: dict) -> list[str]:
    """Build YAML frontmatter lines using JSON-encoded scalars for safe escaping."""
    lines = ["---"]
    for k, v in fields.items():
        if isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        elif isinstance(v, dict):
            lines.append(f"{k}:")
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, dict):
                    lines.append(f"  {sub_k}:")
                    for leaf_k, leaf_v in sub_v.items():
                        lines.append(f"    {leaf_k}: {json.dumps(leaf_v)}")
                elif isinstance(sub_v, (int, float)):
                    lines.append(f"  {sub_k}: {sub_v}")
                else:
                    lines.append(f"  {sub_k}: {json.dumps(sub_v)}")
        else:
            lines.append(f"{k}: {json.dumps(v)}")
    lines.append("---")
    lines.append("")
    return lines


def generate_symbol_markdown_page(mod_key: str, s: dict) -> str:
    """Generates a dedicated Reference Markdown page for a single struct, trait, or function."""
    name = s["name"]
    kind = s["kind"]

    pdoc = s.get("parsed_doc", {})
    file_path = s.get("file", "")
    summary_raw = pdoc.get("summary", "") or (s.get("docstring", "").split("\n")[0] if s.get("docstring") else "")
    description = summary_raw.strip() or f"{name} in strata.{mod_key}."

    md = _frontmatter_yaml({
        "title": name,
        "description": description,
        "editUrl": False,
    })

    traits_str = f" &bull; **Traits**: `{s['traits']}`" if s.get("traits") else ""
    md.append(f"**Module**: [`strata.{mod_key}`](/reference/{mod_key}/) &bull; **Kind**: `{kind}`{traits_str}  ")
    md.append(f"**Source**: [`{file_path}`]({GITHUB_BLOB_BASE}/{file_path})")
    md.append("")

    if kind in ("struct", "trait"):
        type_params = f"[{s['type_params']}]" if s["type_params"] else ""
        traits_decl = f"({s['traits']})" if s.get("traits") else ""

        # Declaration Box
        md.append("```mojo")
        md.append(f"{kind} {name}{type_params}{traits_decl}")
        md.append("```")
        md.append("")

        # Quick Import Box
        md.append("```mojo")
        md.append(f"from strata.{mod_key} import {name}")
        md.append("```")
        md.append("")

        # Summary & Overview
        if pdoc.get("summary"):
            md.append(f"**{pdoc['summary']}**")
            md.append("")
        if pdoc.get("details"):
            md.append(pdoc["details"])
            md.append("")

        # Parameters Table (Compile-Time Parameters)
        params = pdoc.get("parameters", [])
        if params:
            md.append("---")
            md.append("")
            md.append("## Parameters (Compile-Time)")
            md.append("")
            has_types = any(p["type"] for p in params)
            if has_types:
                md.append("| Parameter | Type | Description |")
                md.append("| :--- | :--- | :--- |")
                for p in params:
                    p_name = p["name"]
                    p_type = f"`{p['type']}`" if p["type"] else "—"
                    p_desc = p["description"] or "—"
                    md.append(f"| **`{p_name}`** | {p_type} | {p_desc} |")
            else:
                md.append("| Parameter | Description |")
                md.append("| :--- | :--- |")
                for p in params:
                    p_name = p["name"]
                    p_desc = p["description"] or "—"
                    md.append(f"| **`{p_name}`** | {p_desc} |")
            md.append("")

        # Constructors Section
        constructors = s.get("constructors", [])
        if constructors:
            md.append("---")
            md.append("")
            md.append("## Constructors")
            md.append("")
            for c in constructors:
                c_args = c["args"]
                md.append("```mojo")
                md.append(format_mojo_signature("def __init__", c.get("type_params", ""), c_args))
                md.append("```")
                md.append("")
                c_pdoc = c.get("parsed_doc", {})
                c_sum = c_pdoc.get("summary") or c.get("docstring", "")
                if c_sum:
                    md.append(f"{c_sum}")
                    md.append("")

                sig_types = {}
                for arg in split_args_safe(c_args):
                    if arg not in ("self", "mut self", "out self", "var self"):
                        m_arg = re.match(r"^([a-zA-Z0-9_]+)\s*:\s*(.+)$", arg)
                        if m_arg:
                            sig_types[m_arg.group(1)] = m_arg.group(2).split("=")[0].strip()

                c_params = list(c_pdoc.get("parameters", []) or c_pdoc.get("args", []))
                struct_args_map = {}
                for sec_key in ("attributes", "parameters", "args"):
                    for a in pdoc.get(sec_key, []):
                        desc = a.get("description", "")
                        if desc:
                            struct_args_map[a["name"]] = desc

                if not c_params and sig_types:
                    for s_name, s_type in sig_types.items():
                        c_params.append({
                            "name": s_name,
                            "type": s_type,
                            "description": struct_args_map.get(s_name) or "—",
                        })

                if c_params:
                    md.append("| Argument | Type | Description |")
                    md.append("| :--- | :--- | :--- |")
                    for cp in c_params:
                        cp_name = cp["name"]
                        inferred_type = cp.get("type") or sig_types.get(cp_name, "")
                        cp_type = f"`{inferred_type}`" if inferred_type else "—"
                        cp_desc = cp.get("description") or struct_args_map.get(cp_name) or "—"
                        md.append(f"| **`{cp_name}`** | {cp_type} | {cp_desc} |")
                    md.append("")

        # Arguments Table (Runtime Struct / Hyperparameter Arguments)
        args_list = pdoc.get("args", [])
        if not args_list and s.get("constructors"):
            c_first = s["constructors"][0]
            if c_first.get("parsed_doc", {}).get("args"):
                args_list = c_first["parsed_doc"]["args"]
            elif c_first.get("parsed_doc", {}).get("parameters"):
                args_list = c_first["parsed_doc"]["parameters"]

        if args_list and not constructors:
            md.append("---")
            md.append("")
            header_title = "## Arguments (Runtime)" if params else "## Arguments"
            md.append(header_title)
            md.append("")
            has_types = any(a["type"] for a in args_list)
            if has_types:
                md.append("| Argument | Type | Description |")
                md.append("| :--- | :--- | :--- |")
                for a in args_list:
                    a_name = a["name"]
                    a_type = f"`{a['type']}`" if a["type"] else "—"
                    a_desc = a["description"] or "—"
                    md.append(f"| **`{a_name}`** | {a_type} | {a_desc} |")
            else:
                md.append("| Argument | Description |")
                md.append("| :--- | :--- |")
                for a in args_list:
                    a_name = a["name"]
                    a_desc = a["description"] or "—"
                    md.append(f"| **`{a_name}`** | {a_desc} |")
            md.append("")

        # Attributes Table
        attributes = [a for a in pdoc.get("attributes", []) if not a["name"].startswith("_")]
        if attributes:
            md.append("---")
            md.append("")
            md.append("## Attributes")
            md.append("")
            has_attr_types = any(a["type"] for a in attributes)
            if has_attr_types:
                md.append("| Attribute | Type | Description |")
                md.append("| :--- | :--- | :--- |")
                for a in attributes:
                    a_name = a["name"]
                    a_type = f"`{a['type']}`" if a['type'] else "—"
                    a_desc = a["description"] or "—"
                    md.append(f"| **`{a_name}`** | {a_type} | {a_desc} |")
            else:
                md.append("| Attribute | Description |")
                md.append("| :--- | :--- |")
                for a in attributes:
                    a_name = a["name"]
                    a_desc = a["description"] or "—"
                    md.append(f"| **`{a_name}`** | {a_desc} |")
            md.append("")


        # Methods Index & Detail Cards
        if s.get("methods"):
            public_methods = [m for m in s["methods"] if not m["name"].startswith("_")]
            if public_methods:
                md.append("---")
                md.append("")
                md.append("## Methods Overview")
                md.append("")
                md.append("| Method | Description |")
                md.append("| :--- | :--- |")

                # Group methods by name for clean overload handling
                methods_by_name = {}
                for m in public_methods:
                    methods_by_name.setdefault(m["name"], []).append(m)

                for m_name, overloads in methods_by_name.items():
                    m_sum = ""
                    non_dataset = [ov for ov in overloads if "dataset" not in ov.get("args", "")]
                    for m in non_dataset + [ov for ov in overloads if ov not in non_dataset]:
                        m_pdoc = m.get("parsed_doc", {})
                        cand = m_pdoc.get("summary") or (m.get("docstring", "").split("\n")[0] if m.get("docstring") else "")
                        if cand:
                            m_sum = cand
                            break
                    if not m_sum:
                        m_sum = _infer_method_summary(name, s.get("traits", ""), m_name, overloads[0].get("returns", ""))
                    var_anchor = re.sub(r"[^a-z0-9_-]", "", f"{name}{m_name}".lower())
                    md.append(f"| [`{name}.{m_name}()`](#{var_anchor}) | {m_sum} |")
                md.append("")

                md.append("---")
                md.append("")
                md.append("## Method Details")
                md.append("")

                for m_name, overloads in methods_by_name.items():
                    md.append(f"### `{name}.{m_name}()`")
                    md.append("")

                    # Show all overload signatures cleanly wrapped if needed
                    formatted_sigs = [
                        format_mojo_signature(
                            f"def {m_name}",
                            m.get("type_params", ""),
                            m.get("args", ""),
                            m.get("returns", ""),
                        )
                        for m in overloads
                    ]
                    has_multiline = any("\n" in sig for sig in formatted_sigs)
                    md.append("```mojo")
                    for idx, sig in enumerate(formatted_sigs):
                        if idx > 0 and has_multiline:
                            md.append("")
                        md.append(sig)
                    md.append("```")
                    md.append("")
                    if len(overloads) > 1:
                        traits_str = s.get("traits", "")
                        if "Transformer" in traits_str:
                            md.append("> **Overload Note**: This method accepts either a standard `X: Matrix` or a unified `dataset: Dataset` container.")
                        elif "Regressor" in traits_str or "Classifier" in traits_str:
                            md.append("> **Overload Note**: This method accepts either standard `(X, y)` inputs or a unified `dataset: Dataset` container.")
                        else:
                            md.append("> **Overload Note**: This method supports multiple overloaded call signatures.")
                        md.append("")

                    # Find docstring summary across non-dataset overloads first, then fallback
                    summary_text = ""
                    non_dataset = [ov for ov in overloads if "dataset" not in ov.get("args", "")]
                    for m in non_dataset + [ov for ov in overloads if ov not in non_dataset]:
                        m_pdoc = m.get("parsed_doc", {})
                        if m_pdoc.get("summary"):
                            summary_text = m_pdoc["summary"]
                            break
                        elif m.get("docstring"):
                            summary_text = m["docstring"].split("\n")[0]
                            break
                    if not summary_text:
                        summary_text = _infer_method_summary(name, s.get("traits", ""), m_name, overloads[0].get("returns", ""))

                    if summary_text:
                        md.append(f"{summary_text}")
                        md.append("")

                    # Merge and deduplicate parameters across overloads
                    combined_params = []
                    seen_p_names = set()

                    for m in overloads:
                        m_pdoc = m.get("parsed_doc", {})
                        m_sig_types = {}
                        if m["args"]:
                            for arg in split_args_safe(m["args"]):
                                if arg in ("self", "mut self", "out self", "var self"):
                                    continue
                                arg_match = re.match(r"^([a-zA-Z0-9_]+)\s*:\s*(.+)$", arg)
                                if arg_match:
                                    m_sig_types[arg_match.group(1)] = arg_match.group(2).split("=")[0].strip()

                        m_params = m_pdoc.get("args", []) or m_pdoc.get("parameters", [])
                        if not m_params and m_sig_types:
                            for aname, atype in m_sig_types.items():
                                adesc = "Feature matrix." if aname == "X" else ("Target vector / class labels." if aname == "y" else ("Dataset container." if aname == "dataset" else "—"))
                                m_params.append({"name": aname, "type": atype, "description": adesc})

                        for p in m_params:
                            p_copy = dict(p)
                            p_name = p_copy["name"]
                            if not p_copy.get("type") and p_name in m_sig_types:
                                p_copy["type"] = m_sig_types[p_name]
                            traits_str = s.get("traits", "")
                            if p_name == "dataset":
                                if "Transformer" in traits_str:
                                    p_copy["description"] = "Dataset container holding feature matrix. *(Can be provided alternatively in place of X)*"
                                elif "Classifier" in traits_str or "Regressor" in traits_str:
                                    p_copy["description"] = "Dataset container holding feature matrix and targets. *(Can be provided alternatively in place of (X, y))* "
                                else:
                                    p_copy["description"] = "Dataset container holding data records. *(Overloaded alternative)*"
                            elif p_name == "X" and not p_copy["description"]:
                                p_copy["description"] = "Feature matrix of shape $(N, D)$."
                            elif p_name == "y" and not p_copy["description"]:
                                p_copy["description"] = "Target vector / class labels of length $N$."

                            if p_name not in seen_p_names:
                                seen_p_names.add(p_name)
                                combined_params.append(p_copy)

                    if combined_params:
                        md.append("| Parameter | Type | Description |")
                        md.append("| :--- | :--- | :--- |")
                        for mp in combined_params:
                            mp_name = mp["name"]
                            mp_type = f"`{mp['type']}`" if mp["type"] else "—"
                            mp_desc = mp["description"] or "—"
                            md.append(f"| **`{mp_name}`** | {mp_type} | {mp_desc} |")
                        md.append("")

                    # Returns
                    returns_text = ""
                    for m in overloads:
                        m_pdoc = m.get("parsed_doc", {})
                        if m_pdoc.get("returns"):
                            ret_type = f"`{m['returns']}` — " if m['returns'] else ""
                            returns_text = f"**Returns**: {ret_type}{m_pdoc['returns']}"
                            break
                        elif m.get("returns"):
                            returns_text = f"**Returns**: `{m['returns']}`"
                            break

                    if returns_text:
                        md.append(returns_text)
                        md.append("")

                    md.append("---")
                    md.append("")
        # Examples
        if pdoc.get("examples"):
            while md and (md[-1].strip() == "" or md[-1].strip() == "---"):
                md.pop()
            md.append("---")
            md.append("")
            md.extend(format_examples_markdown(pdoc["examples"]))


    elif kind == "function":
        overloads = s.get("overloads", [s])
        formatted_sigs = [
            format_mojo_signature(
                f"def {name}",
                ov.get("type_params", ""),
                ov.get("args", ""),
                ov.get("returns", ""),
            )
            for ov in overloads
        ]
        has_multiline = any("\n" in sig for sig in formatted_sigs)
        md.append("```mojo")
        for idx, sig in enumerate(formatted_sigs):
            if idx > 0 and has_multiline:
                md.append("")
            md.append(sig)
        md.append("```")
        md.append("")
        if len(overloads) > 1:
            md.append("> **Overload Note**: This function provides multiple overloaded signatures.")
            md.append("")

        md.append("```mojo")
        md.append(f"from strata.{mod_key} import {name}")
        md.append("```")
        md.append("")

        if pdoc.get("summary"):
            md.append(f"**{pdoc['summary']}**")
            md.append("")
        if pdoc.get("details"):
            md.append(pdoc["details"])
            md.append("")

        if pdoc.get("parameters"):
            md.append("---")
            md.append("")
            md.append("## Parameters")
            md.append("")
            md.append("| Parameter | Type | Description |")
            md.append("| :--- | :--- | :--- |")
            for p in pdoc["parameters"]:
                p_name = p["name"]
                p_type = f"`{p['type']}`" if p["type"] else "—"
                p_desc = p["description"] or "—"
                md.append(f"| **`{p_name}`** | {p_type} | {p_desc} |")
            md.append("")

        if pdoc.get("returns"):
            ret_type = f"`{s['returns']}` — " if s['returns'] else ""
            md.append(f"**Returns**: {ret_type}{pdoc['returns']}")
            md.append("")

        if pdoc.get("examples"):
            while md and (md[-1].strip() == "" or md[-1].strip() == "---"):
                md.pop()
            md.append("---")
            md.append("")
            md.extend(format_examples_markdown(pdoc["examples"]))


    return "\n".join(md)




def generate_module_index_page(mod_key: str, meta: dict, symbols: list) -> str:
    """Generates the module index page listing all structs, traits, and functions in that module."""
    md = _frontmatter_yaml({
        "title": f"strata.{mod_key}",
        "description": meta["description"],
        "editUrl": False,
        "sidebar": {
            "label": "Overview",
            "order": 0,
        },
    })
    md.append(meta["description"])
    md.append("")
    md.append("---")
    md.append("")

    structs = [s for s in symbols if s["kind"] == "struct"]
    traits = [s for s in symbols if s["kind"] == "trait"]
    functions = [s for s in symbols if s["kind"] == "function"]

    if structs:
        md.append("## Structs & Classes")
        md.append("")
        md.append("| Struct | Description |")
        md.append("| :--- | :--- |")
        for s in structs:
            name = s["name"]
            summary = s.get("parsed_doc", {}).get("summary", "") or s.get("docstring", "").split("\n")[0] or "—"
            md.append(f"| [`{name}`](/reference/{mod_key}/{name.lower()}/) | {summary} |")
        md.append("")

    if traits:
        md.append("## Traits")
        md.append("")
        md.append("| Trait | Description |")
        md.append("| :--- | :--- |")
        for s in traits:
            name = s["name"]
            summary = s.get("parsed_doc", {}).get("summary", "") or s.get("docstring", "").split("\n")[0] or "—"
            md.append(f"| [`{name}`](/reference/{mod_key}/{name.lower()}/) | {summary} |")
        md.append("")

    if functions:
        md.append("## Functions")
        md.append("")
        md.append("| Function | Description |")
        md.append("| :--- | :--- |")
        for s in functions:
            name = s["name"]
            summary = s.get("parsed_doc", {}).get("summary", "") or s.get("docstring", "").split("\n")[0] or "—"
            md.append(f"| [`{name}`](/reference/{mod_key}/{name.lower()}/) | {summary} |")
        md.append("")

    return "\n".join(md)


def _write_if_changed(path: Path, content: str) -> bool:
    """Write UTF-8 content only if missing or changed, avoiding watcher churn."""
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    path.write_text(content, encoding="utf-8")
    return True


def write_site_metadata(version: str, module_symbols_map: dict):
    """Writes structured metadata consumed by the Astro Starlight homepage."""
    modules = []
    total_symbols = 0
    for mod_key, meta in MODULE_METADATA.items():
        syms = module_symbols_map.get(mod_key, [])
        count = len(syms)
        total_symbols += count
        modules.append({
            "key": mod_key,
            "title": meta["title"],
            "description": meta["description"],
            "symbolCount": count,
            "href": f"/reference/{mod_key}/",
        })

    SITE_META_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": version,
        "baseUrl": DOCS_BASE_URL,
        "totalModules": len(modules),
        "totalSymbols": total_symbols,
        "modules": modules,
    }
    _write_if_changed(SITE_META_FILE, json.dumps(payload, indent=2) + "\n")
    print(f"  ✓ Generated {SITE_META_FILE.relative_to(ROOT_DIR)} ({len(modules)} modules, {total_symbols} symbols)")


def _merge_module_symbols(symbols: list) -> list:
    """Merge overloaded top-level functions with the same name into one entry."""
    merged = []
    fn_by_name = {}
    for s in symbols:
        if s["kind"] != "function":
            merged.append(s)
            continue
        name = s["name"]
        if name not in fn_by_name:
            entry = dict(s)
            entry["overloads"] = [s]
            fn_by_name[name] = entry
            merged.append(entry)
        else:
            existing = fn_by_name[name]
            existing["overloads"].append(s)
            if not existing.get("parsed_doc", {}).get("summary") and s.get("parsed_doc", {}).get("summary"):
                existing["docstring"] = s["docstring"]
                existing["parsed_doc"] = s["parsed_doc"]
    return merged


def main():
    version = resolve_and_sync_version()
    print(f"Generating Strata v{version} Reference Documentation for Starlight...")

    REF_DIR.mkdir(parents=True, exist_ok=True)
    expected_files: set[Path] = set()

    module_symbols_map = {}

    for mod_key, meta in MODULE_METADATA.items():
        mod_ref_dir = REF_DIR / mod_key
        mod_ref_dir.mkdir(parents=True, exist_ok=True)

        module_symbols = []
        for rel_file in meta["files"]:
            file_path = STRATA_DIR / rel_file
            symbols = extract_mojo_symbols(file_path)
            module_symbols.extend(symbols)

        module_symbols = _merge_module_symbols(module_symbols)
        module_symbols_map[mod_key] = module_symbols

        # 1. Generate Module Index Page (e.g. website/src/content/docs/reference/ensemble/index.md)
        index_content = generate_module_index_page(mod_key, meta, module_symbols)
        index_file = mod_ref_dir / "index.md"
        _write_if_changed(index_file, index_content)
        expected_files.add(index_file.resolve())

        # 2. Generate Individual Symbol Pages (e.g. website/src/content/docs/reference/ensemble/RandomForestClassifier.md)
        for s in module_symbols:
            sym_page_content = generate_symbol_markdown_page(mod_key, s)
            sym_page_file = mod_ref_dir / f"{s['name']}.md"
            _write_if_changed(sym_page_file, sym_page_content)
            expected_files.add(sym_page_file.resolve())

        print(f"  ✓ Generated website/src/content/docs/reference/{mod_key}/ (1 index + {len(module_symbols)} pages)")

    for existing in list(REF_DIR.rglob("*")):
        if existing.is_file() and existing.resolve() not in expected_files:
            existing.unlink()
    for existing_dir in sorted(
        (p for p in REF_DIR.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        try:
            existing_dir.rmdir()
        except OSError:
            pass

    write_site_metadata(version, module_symbols_map)
    print("✨ Documentation generation complete!")


if __name__ == "__main__":
    main()
