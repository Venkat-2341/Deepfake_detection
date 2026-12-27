"""Models 1 and 2. Both take the hand-made features and return P(fake)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logistic_regression(seed, C):
    """A weighted sum of features. Scaling is needed so weights are comparable."""
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed))


def random_forest(seed, **options):
    """Many decision trees that vote. Can use combinations of features."""
    return RandomForestClassifier(class_weight="balanced_subsample", n_jobs=24, random_state=seed, **options)


BUILDERS = {"logistic_regression": logistic_regression, "random_forest": random_forest}
