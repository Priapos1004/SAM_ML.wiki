The classifier model are wrapper classes for _(mostly)_ sklearn models or models that meet the sklearn API estimator conditions.

# initialise Model

<details>
<summary>use one of the following wrapper classes <em>(click me!)</em></summary>

* 'RandomForestClassifier': RFC
* 'LogisticRegression': LR
* 'DecisionTreeClassifier': DCT
* 'SupportVectorClassifier': SVC
* 'MLP Classifier': MLPC
* 'GradientBoostingMachine': GBM
* 'AdaBoostClassifier': ABC
* 'KNeighborsClassifier': KNC
* 'ExtraTreesClassifier': ETC
* 'GaussianNaiveBayes': GNB
* 'BernoulliNaiveBayes': BNB
* 'GaussianProcessClassifier': GPC
* 'QuadraticDiscriminantAnalysis': QDA
* 'LinearDiscriminantAnalysis': LDA
* 'BaggingClassifier': BC
* 'LinearSupportVectorClassifier': LSVC
* 'XGBoostClassifier': XGBC
</details>

Every class has a parameter **model_name** that is used in loading bars (e.g. RandomCVsearch) to show which model is running.

Additionally, you can add all parameters of the wrapped model.

example 1:

```
from sam_ml.models import LR

model = LR()
```

example 2:

```
from sam_ml.models import LR

model = LR(model_name="LogisticRegression (elasticnet penalty)", penalty="elasticnet", solver="saga", l1_ratio=0.5)
```

# train model

Every classifier has a _train_- **and** _fit_-method. They both use the _fit_-method of the wrapped model, but the _train_-method returns the **train time** and the **train score** of the model (also saves the feature names for using them in the _feature_importance_-method). The _train_-method also prints the train time and score in the console if `console_out: bool = True`.

example:

```
# load data
from sklearn.datasets import load_iris
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)

# train model
from sam_ml.models import LR

model = LR()
model.train(X, y)
```

# evaluate model

The _evaluate_-method uses test data for x and y to evaluate the trained model and returns the scores as a dictionary (`{'accuracy': ..., 'precision': ..., 'recall': ..., 's_score': ..., 'l_score': ...}`). It also has parameters for an advanced scoring (see scoring page). The _evaluate_-method also prints the scores and a classification-report in the console if `console_out: bool = True`.

example:

```
# load data
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)
x_train, x_test, y_train, y_test = train_test_split(X,y, train_size=0.80, random_state=42)

# train and evaluate model
from sam_ml.models import LR

model = LR()
model.train(x_train, y_train)
model.evaluate(x_test, y_test)
```

example output (`console_out: bool = True` is default in _train_- and _evaluate_-method):

<img width="500" alt="Screenshot 2023-06-28 at 11 15 06" src="https://github.com/Priapos1004/SAM_ML/assets/76175242/77417a0f-1aed-4553-8a8f-84b2b1419a01">

# feature importance

Nearly all models have a _feature importance_-method _(excluded: KNC, GNB, BNB, GPC, QDA, BC)_. You can only use the method if you trained your model with the _train_-method _(fit-method does not work)_. The method has no input parameters and returns a **matplotlib** `plt.show` object.

example:
```
# load data
from sklearn.datasets import load_iris
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)

# train model
from sam_ml.models import RFC
model = RFC()
model.train(X, y)

# plot feature importance
model.feature_importance()
```

generated plot:

<img width="500" alt="Screenshot 2023-06-27 at 21 03 16" src="https://github.com/Priapos1004/SAM_ML/assets/76175242/03f43d38-6989-4b44-a5ea-d0e44db89c1d">

