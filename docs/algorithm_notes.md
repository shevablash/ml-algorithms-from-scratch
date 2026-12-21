# Mathematical Notes

This document summarizes the mathematical ideas behind the algorithms implemented in this repository. It focuses on the core mechanics and on the design choices made in this project, rather than attempting to provide a complete textbook treatment.

The notation is kept consistent where possible:

- \(X \in \mathbb{R}^{n \times d}\) is a feature matrix with \(n\) samples and \(d\) features.
- \(x_i \in \mathbb{R}^{d}\) is the feature vector of sample \(i\).
- \(y_i\) is the target value or class label.
- \(n\) is the number of samples and \(d\) is the number of features.

---

## 1. Normalization

### Idea

Features can have different units and scales. A feature measured in thousands may dominate distance calculations or optimization steps compared with a feature measured in fractions. Standardization transforms each feature so that it has zero mean and unit standard deviation.

For a feature \(x = (x_1,\ldots,x_n)\), its mean is

\[
\mu = \frac{1}{n}\sum_{i=1}^{n}x_i,
\]

and its population standard deviation is

\[
\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2}.
\]

Each value is transformed as

\[
z_i = \frac{x_i-\mu}{\sigma}.
\]

After standardization, the transformed feature has mean zero and (when \(\sigma > 0\)) population variance one.

### Procedure

1. Compute the mean of the input values.
2. Compute the population standard deviation.
3. Subtract the mean from every value.
4. Divide each centered value by the standard deviation.

### Implementation notes

The project's `normalize` function operates on a one-dimensional list of values and returns a standardized list. It uses the population standard deviation, i.e. the denominator is \(n\), not \(n-1\). Empty input and zero standard deviation are rejected because the requested transformation is undefined in those cases.

This function is a direct transformation, not a fitted preprocessing object: it does not store training statistics for later application to a separate dataset. In a production pipeline, statistics must be computed on the training data only and then reused unchanged on validation and test data to avoid data leakage.

---

## 2. Linear Regression

### Problem

Linear regression models a continuous target as a linear function of the input features:

\[
\hat{y}_i = w^\top x_i + b,
\]

where \(w \in \mathbb{R}^{d}\) is the coefficient vector and \(b\) is the intercept.

For a dataset, predictions can be written in matrix form. Append a column of ones to \(X\) and combine the coefficients and intercept:

\[
\widetilde{X} =
\begin{bmatrix}
x_1^\top & 1\\
\vdots & \vdots\\
x_n^\top & 1
\end{bmatrix},
\qquad
\theta =
\begin{bmatrix}
w\\b
\end{bmatrix}.
\]

Then \(\hat{y} = \widetilde{X}\theta\).

### Objective: ordinary least squares

The ordinary least squares (OLS) objective minimizes the sum of squared residuals:

\[
J(\theta) = \|\widetilde{X}\theta-y\|_2^2
= \sum_{i=1}^{n}(\hat{y}_i-y_i)^2.
\]

If the design matrix has full column rank, the normal-equation solution is

\[
\theta = (\widetilde{X}^\top\widetilde{X})^{-1}
\widetilde{X}^\top y.
\]

Explicitly forming the inverse is generally undesirable numerically. A least-squares solver instead computes a solution using a numerically more robust factorization-based method and can handle rank-deficient or underdetermined systems.

### Procedure

1. Validate the dimensions and values of \(X\) and \(y\).
2. Add a column of ones to \(X\) to represent the intercept.
3. Solve the least-squares problem.
4. Store the feature coefficients and intercept.
5. For prediction, calculate \(Xw+b\).

### Implementation notes

The implementation uses `numpy.linalg.lstsq` rather than explicitly calculating a matrix inverse. The fitted coefficient vector and intercept are stored separately. Prediction checks that the model has been fitted and that the number of input features matches the training data.

OLS provides a closed-form numerical solution to the optimization problem; this implementation does not use gradient descent. The model is linear in its parameters and can represent nonlinear relationships only when nonlinear transformations or interaction features are supplied explicitly.

---

## 3. Logistic Regression

### Problem

Logistic regression is a linear classifier for binary targets. It first computes a linear score

\[
z_i = w^\top x_i+b
\]

and maps the score to a probability using the sigmoid function:

\[
\sigma(z) = \frac{1}{1+e^{-z}},
\qquad
P(y_i=1\mid x_i)=\sigma(z_i).
\]

The probability of class zero is \(1-\sigma(z_i)\).

### Loss function

For binary labels \(y_i\in\{0,1\}\), the binary cross-entropy (log loss) is

\[
\ell_i =
-\left[
y_i\log(p_i)+(1-y_i)\log(1-p_i)
\right],
\]

where \(p_i=\sigma(z_i)\). The objective is the mean loss over the training samples:

\[
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}\ell_i.
\]

For a batch of \(m\) samples, the gradients are

\[
\nabla_w J = \frac{1}{m}X^\top(p-y),
\qquad
\frac{\partial J}{\partial b}
=\frac{1}{m}\sum_{i=1}^{m}(p_i-y_i).
\]

A gradient-descent update with learning rate \(\eta\) is

\[
w \leftarrow w-\eta\nabla_wJ,
\qquad
b \leftarrow b-\eta\frac{\partial J}{\partial b}.
\]

### Mini-batch training

Instead of calculating gradients over the entire dataset for every update, mini-batch gradient descent divides the data into smaller batches. Each batch produces one parameter update. Shuffling the sample order between epochs can reduce sensitivity to the original ordering.

### Prediction

The probability output is \(p_i\). A threshold \(t\) converts it into a class:

\[
\hat{y}_i =
\begin{cases}
1,&p_i\ge t,\\
0,&p_i<t.
\end{cases}
\]

The conventional default threshold is \(0.5\), but it can be changed to trade precision against recall.

### Implementation notes

The project initializes weights and bias to zero and implements mini-batch gradient descent with configurable learning rate, number of epochs, batch size, shuffling, and random state. The sigmoid calculation is implemented with numerically stable branches to avoid unnecessary overflow for large positive or negative scores. `predict_proba` returns both class probabilities, while `predict` applies a validated threshold.

The implementation is for binary classification. It does not automatically choose a decision threshold or calibrate probabilities. Performance depends on feature scaling, learning rate, batch size, and the number of epochs.

---

## 4. K-Nearest Neighbors (KNN)

### Idea

KNN is a non-parametric, instance-based method. It does not learn a compact set of coefficients during fitting; instead, it stores the training samples and predicts from the closest observations.

For a query point \(x\), the algorithm finds the \(k\) training samples with the smallest distance to \(x\). The predicted class is selected from their labels.

### Distance metrics

For vectors \(x,z\in\mathbb{R}^{d}\), common metrics include:

**Euclidean distance**

\[
d_2(x,z)=\sqrt{\sum_{j=1}^{d}(x_j-z_j)^2}.
\]

**Manhattan distance**

\[
d_1(x,z)=\sum_{j=1}^{d}|x_j-z_j|.
\]

**Minkowski distance**

\[
d_p(x,z)=
\left(\sum_{j=1}^{d}|x_j-z_j|^p\right)^{1/p},
\qquad p\ge1.
\]

Euclidean and Manhattan distances are special cases of the Minkowski metric with \(p=2\) and \(p=1\), respectively.

### Voting

With uniform weights, each neighbor contributes one vote. The class score is proportional to the number of neighbors belonging to that class.

With distance weights, closer neighbors contribute more:

\[
\alpha_i = \frac{1}{d(x,x_i)}.
\]

The class score is the sum of weights for neighbors belonging to that class. If one or more selected neighbors have zero distance, the implementation gives the prediction to the exact-match neighbors rather than allowing division by zero.

Class probabilities are obtained by normalizing the class scores across classes.

### Procedure

1. Store the training feature matrix and labels.
2. Compute distances from a query point to all stored training samples.
3. Select the \(k\) smallest distances.
4. Aggregate their labels using uniform or distance-based weights.
5. Normalize class scores to obtain probabilities; select the highest-scoring class.

### Implementation notes

The classifier supports Euclidean, Manhattan, and Minkowski distances, along with uniform and distance weighting. The number of neighbors and Minkowski parameter are validated. Since KNN relies on distances, feature scaling is especially important.

Prediction cost grows with the number of stored samples and feature dimensions because distances are computed against the training set. KNN also stores the training data, making it a memory-based rather than a compact parametric model.

---

## 5. Decision Tree Classifier

### Idea

A decision tree recursively partitions the feature space using rules of the form

\[
x_j \le t
\]

for a selected feature \(j\) and threshold \(t\). Each split creates left and right child nodes. A leaf predicts a class, commonly the majority class among the samples reaching that leaf.

### Impurity

A node is pure when all samples belong to the same class. Impurity measures how mixed the class distribution is.

**Gini impurity**

\[
G(S)=1-\sum_{k=1}^{K}p_k^2,
\]

where \(p_k\) is the fraction of samples in class \(k\).

**Entropy**

\[
H(S)=-\sum_{k=1}^{K}p_k\log_2 p_k,
\]

with the convention \(0\log_2 0=0\).

Both measures are zero for a pure node and larger for more mixed class distributions.

### Split quality

For a candidate split of parent set \(S\) into left and right subsets \(S_L,S_R\), the weighted child impurity is

\[
I_{\text{children}} =
\frac{|S_L|}{|S|}I(S_L)
+
\frac{|S_R|}{|S|}I(S_R).
\]

The impurity decrease is

\[
\Delta I =
I(S)-I_{\text{children}}.
\]

The algorithm selects the split with the largest impurity decrease (equivalently, the smallest weighted child impurity for a fixed parent).

For a numerical feature, candidate thresholds can be formed between adjacent distinct sorted feature values. A midpoint threshold separates the corresponding values without placing a training observation exactly on the boundary.

### Recursive construction

1. Check whether a stopping condition has been reached.
2. Enumerate candidate feature/threshold splits.
3. Reject splits that violate minimum leaf-size constraints.
4. Calculate the weighted impurity of each valid split.
5. Select the best split.
6. Partition the samples and recursively build the left and right subtrees.
7. If no valid split exists, create a leaf using the majority class.

Common stopping controls include maximum tree depth and minimum sample counts for splitting and for leaves.

### Implementation notes

The project supports Gini impurity and entropy, recursive binary splitting, depth and sample-count constraints, and feature subsampling through `max_features`. Tree nodes are represented as dictionaries containing split information or a leaf prediction. A dictionary representation keeps the tree structure explicit without introducing a separate node class whose methods are not needed by this implementation.

Decision trees can model nonlinear decision boundaries and interactions, but individual trees can be unstable and prone to overfitting. Depth and sample constraints limit complexity; they do not guarantee optimal generalization.

---

## 6. Random Forest Classifier

### Idea

A random forest is an ensemble of decision trees. It reduces the variance of a single tree by training multiple diverse trees and aggregating their predictions.

Two sources of randomness are central:

1. **Bootstrap sampling:** each tree is trained on a sample drawn from the training set with replacement.
2. **Random feature subsets:** at each split, a tree considers only a subset of available features.

These mechanisms reduce correlation between trees, which makes aggregation more effective.

### Bootstrap samples

For a training set of \(n\) observations, a bootstrap dataset is created by drawing \(n\) indices independently with replacement. Some original observations may appear multiple times, while others are not selected for that tree.

For a single bootstrap sample, the probability that a particular observation is not selected in one draw is \(1-1/n\). After \(n\) draws, its probability of being absent is

\[
\left(1-\frac{1}{n}\right)^n
\approx e^{-1}.
\]

Thus, roughly 36.8% of observations are expected to be out-of-bag (OOB) for a tree.

### Aggregation

For classification, each tree predicts a class. The forest prediction is the majority vote:

\[
\hat{y}(x)=
\operatorname{mode}
\{T_1(x),T_2(x),\ldots,T_B(x)\},
\]

where \(B\) is the number of trees.

### Out-of-bag evaluation

An observation can be evaluated using only trees whose bootstrap samples did not contain that observation. Its OOB prediction aggregates those trees' predictions. OOB accuracy compares these predictions with the true labels over observations that received at least one OOB prediction.

OOB evaluation provides an internal estimate without reserving a separate validation split, although it is not a substitute for a carefully designed final test set.

### Implementation notes

The project combines bootstrap sampling, independently seeded trees, feature subsampling, majority voting, and OOB accuracy. It aggregates hard class predictions using majority voting and exposes a `predict` method; class-probability estimation is not implemented. Independent random states make the trees' random choices reproducible while avoiding identical random streams.

A forest generally offers better stability than one unconstrained tree, at the cost of more computation and memory. Its performance depends on the number and depth of trees, feature sampling, and data characteristics.

---

## 7. K-Means

### Problem

K-Means partitions \(n\) observations into \(K\) clusters. Each cluster is represented by its centroid, the mean of the points assigned to that cluster.

The objective is to minimize the within-cluster sum of squared distances (inertia):

\[
J(C,\mu)=
\sum_{i=1}^{n}
\|x_i-\mu_{c_i}\|_2^2,
\]

where \(c_i\in\{1,\ldots,K\}\) is the cluster assignment of sample \(i\), and \(\mu_k\) is centroid \(k\).

### Lloyd's algorithm

K-Means alternates between two steps:

**Assignment step**

Assign each sample to its nearest centroid:

\[
c_i = \arg\min_{k\in\{1,\ldots,K\}}
\|x_i-\mu_k\|_2^2.
\]

**Update step**

Recalculate each centroid as the mean of the samples assigned to it:

\[
\mu_k =
\frac{1}{|C_k|}
\sum_{i:c_i=k}x_i.
\]

The two steps repeat until assignments or centroids stop changing sufficiently, or a maximum number of iterations is reached.

Each step does not increase the K-Means objective, but the algorithm can converge to a local minimum. Initialization therefore matters.

### Initialization

**Random initialization** selects initial centroids from the data (or according to the implementation's random initialization procedure).

**K-Means++** spreads initial centroids out probabilistically. After selecting the first center, each subsequent point is selected with probability proportional to its squared distance from the nearest already selected center:

\[
P(x_i\text{ selected}) =
\frac{D(x_i)^2}{\sum_j D(x_j)^2},
\]

where \(D(x_i)\) is the distance from \(x_i\) to its nearest selected center.

Multiple initializations run the algorithm from different starting points; the solution with the smallest inertia is retained.

### Implementation notes

The implementation supports random and K-Means++ initialization, multiple initializations, and inertia as the within-cluster sum of squared distances. Random initialization selects initial centroids from the training samples without replacement. If a cluster becomes empty, its centroid is moved to the sample with the greatest distance from its assigned centroid. Random states make initialization reproducible.

K-Means assumes that a mean is a meaningful cluster representative and uses Euclidean geometry. It can perform poorly on clusters with strongly different sizes, densities, or non-spherical shapes. Feature scaling can materially change the result.

---

## 8. Principal Component Analysis (PCA)

### Idea

PCA is a linear dimensionality-reduction method. It finds orthogonal directions, called principal components, that capture as much variance in the data as possible.

Given a centered data matrix \(X_c\), the population covariance convention used here is

\[
\Sigma = \frac{1}{n}X_c^\top X_c.
\]

The covariance matrix is symmetric and positive semidefinite. Its eigenvectors define principal directions, and its eigenvalues quantify the variance along those directions:

\[
\Sigma v_j = \lambda_j v_j.
\]

Eigenvectors are ordered by descending eigenvalue so that the first component captures the largest possible variance, the second captures the largest remaining variance subject to orthogonality, and so on.

### Projection

Let \(V_k\in\mathbb{R}^{d\times k}\) contain the first \(k\) principal eigenvectors as columns. The lower-dimensional representation is

\[
Z = X_c V_k.
\]

The approximate reconstruction in the original feature space is

\[
\widehat{X}=ZV_k^\top+\mu,
\]

where \(\mu\) is the original feature-wise mean.

### Explained variance

The explained variance ratio of component \(j\) is

\[
r_j=\frac{\lambda_j}{\sum_{\ell=1}^{d}\lambda_\ell}.
\]

The cumulative explained variance for the first \(k\) components is

\[
R_k=\sum_{j=1}^{k}r_j.
\]

It describes the fraction of total variance retained by the selected components. It is not, by itself, a guarantee that the same fraction of predictive information is preserved for a particular target.

### Choosing the number of components

The number of retained components can be specified directly as an integer \(k\), or selected by a target explained-variance threshold \(\alpha\in(0,1]\). An integer component count is capped at \(\min(n,d)\), where \(n\) is the number of samples and \(d\) is the number of features. For the latter, choose the smallest \(k\) for which

\[
R_k\ge\alpha.
\]

### Implementation notes

The project centers the input data, constructs the covariance matrix using the \(1/n\) convention, and uses an eigendecomposition of the symmetric covariance matrix. Components are ordered by descending eigenvalue. The implementation supports an explicit integer component count, retaining all components, or selecting the smallest count that reaches a requested explained-variance threshold.

PCA is sensitive to feature scales, so standardization may be appropriate before fitting when features use different units. The signs of eigenvectors are mathematically arbitrary: a component and its negation describe the same principal direction. PCA captures linear variance structure and may not preserve nonlinear structure or target-relevant information.

---

## Further reading

These notes describe the mathematical core needed to understand the implementations. For deeper study, useful topics include numerical linear algebra, statistical learning theory, bias-variance trade-off, optimization, model evaluation, and the effect of preprocessing on learning algorithms.
