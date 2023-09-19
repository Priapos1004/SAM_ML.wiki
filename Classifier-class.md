The classifier model are wrapper classes for _(mostly)_ sklearn models or models that meet the sklearn API estimator conditions. This means every model and also wrapper has the following methods:

* fit(x_train: pd.DataFrame, y_train: pd.Series) -> None --- trains the model
* predict(x_test: pd.DataFrame) -> list with predictions --- predicts y values for given x values
* score(x_train: pd.DataFrame, y_train: pd.Series) -> float --- returns train score of model on train data
* get_params(self, deep: bool = True) -> dict --- returns parameters of model (see [sklearn API](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html))
* set_params(self, **params) -> self --- change parameters of model (see [sklearn API](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html))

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
from sam_ml.models.classifier import LR

model = LR()
```

example 2:

```
from sam_ml.models.classifier import LR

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
from sam_ml.models.classifier import LR

model = LR()
model.train(X, y)
```

# evaluate model

The _evaluate_-method uses test data for x and y to evaluate the trained model and returns the scores as a dictionary (`{'accuracy': ..., 'precision': ..., 'recall': ..., 's_score': ..., 'l_score': ...}`). It also has parameters for an advanced scoring (see [scoring page](https://github.com/Priapos1004/SAM_ML/wiki#scoring)). The _evaluate_-method also prints the scores and a classification-report in the console if `console_out: bool = True`. You can also use the _evaluate_score_-method that uses additionally the **scoring** parameter and only returns a float of the chosen score.

example (_evaluate_-method):

```
# load data
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)
x_train, x_test, y_train, y_test = train_test_split(X,y, train_size=0.80, random_state=42)

# train and evaluate model
from sam_ml.models.classifier import LR

model = LR()
model.train(x_train, y_train)
model.evaluate(x_test, y_test)
```

example output (`console_out: bool = True` is default in _train_- and _evaluate_-method):

<img width="500" alt="evaluate method console output" src="https://github.com/Priapos1004/SAM_ML/assets/76175242/77417a0f-1aed-4553-8a8f-84b2b1419a01">

example (_evaluate_score_-method):
```
# load data
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)
x_train, x_test, y_train, y_test = train_test_split(X,y, train_size=0.80, random_state=42)

# train and evaluate model
from sam_ml.models.classifier import LR

model = LR()
model.train(x_train, y_train)
recall = model.evaluate_score(x_test, y_test, scoring="recall")
print(f"recall: {recall}")
```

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
from sam_ml.models.classifier import RFC
model = RFC()
model.train(X, y)

# plot feature importance
model.feature_importance()
```

generated plot:

<img width="500" alt="feature importance plot" src="https://github.com/Priapos1004/SAM_ML/assets/76175242/03f43d38-6989-4b44-a5ea-d0e44db89c1d">

# cross-validation

The results of both of the following methods will be saved in the attribute **cv_scores: dict[str, float]** of the wrapper class. The returned scores are "accuracy", "precision", "recall", "s_score", "l_score", train_score", and "train_time" (see [scoring page](https://github.com/Priapos1004/SAM_ML/wiki#scoring)). In both methods, you can change the scoring parameters for the scores that will be saved. The methods will print the scores in the console if `console_out: bool = True`.

## random splits

The _cross_validation_-method does **cv_num** random splits of the data.

example:
```
# load data
from sklearn.datasets import load_iris
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)

# train model
from sam_ml.models.classifier import RFC
model = RFC()

# cross validation
model.cross_validation(X, y, cv_num=5)
```

## all-vs-one

In the _cross_validation_small_data_-method, the model will be trained on all datapoints except one and then tested on this last one. This will be repeated for all datapoints so that we have our predictions for all datapoints.

**Advantage:** optimal use of information for training

**Disadvantage:** long train time

This concept is very useful for small datasets (datapoints < 150) because the long train time is still not too long and especially with a small amount of information for the model, it is important to use all the information one has for the training.

example:
```
# load data
from sklearn.datasets import load_iris
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)

# train model
from sam_ml.models.classifier import RFC
model = RFC()

# cross validation
model.cross_validation_small_data(X, y)
```

# hyperparameter tuning

Every wrapper class has the attribute **grid** which is a ConfigSpace.Configuration (see [ConfigSpace API](https://automl.github.io/ConfigSpace/main/)) and defines the hyperparameter space of the model that shall be searched. The values in it are researched values that work often pretty good. You can overwrite the grid with `replace_grid(self, new_grid: ConfigurationSpace)`. Both following methods try out **n_trails** configurations of the model and evaluate them with **cv_num** cross-validation splits (or with all-vs-one cross validation if `small_data_eval: bool = True`). You can define the scoring that shall be used to evaluate the best model (see [scoring page](https://github.com/Priapos1004/SAM_ML/wiki#scoring)). You can get one random parameter set with the _get_random_config_-method (returns dict) and **n_trails** parameter sets with the _get_random_configs_-method (returns list of ConfigSpace.Configuration). The _get_random_configs_-method can also return less than **n_trails** parameter sets (the duplicates are removed in the end).

example:
```
# initialise model
from sam_ml.models.classifier import RFC
model = RFC()

# get random config
config = model.get_random_config()

# get random configs
configs = model.get_random_configs(n_trails=10)
```

## randomCVsearch

The _randomCVsearch_-method will try out random configurations from the hyperparameter space and returns the best hyperparameter set and its score.

example:
```
# load data
from sklearn.datasets import load_iris
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)

# initialise model
from sam_ml.models.classifier import RFC
model = RFC()

# use randomCVsearch
best_hyperparam, best_score = model.randomCVsearch(X, y, n_trails=20, cv_num=5, scoring="recall")
print(f"best hyperparameters: {best_hyperparam}, score: {best_score}")
```

NOTE: if you interrupt the keyboard during the run of randomCVsearch, the interim result will be returned:

<img width="500" alt="Keyboard interrupt randomCVsearch" src="https://github.com/Priapos1004/SAM_ML/assets/76175242/3165fae3-d031-4bbe-8214-0d25164a7e62">

## smac_search _[only in the version `with_swig`]_

The _smac_search_-method will more "intelligent" search your hyperparameter space than the randomCVsearch and returns the best hyperparameter set. Additionally to the **n_trails** parameter, it also takes a **walltime_limit** parameter that defines the maximum time in seconds that the search will take. After this time, the best hyperparameter set so far will be returned. (it uses the **HyperparameterOptimizationFacade** of the SMAC3 library, see [documentation](https://automl.github.io/SMAC3/main/))

example:
```
# load data
from sklearn.datasets import load_iris
df = load_iris()
y = pd.Series(df.target)
X = pd.DataFrame(df.data, columns=df.feature_names)

# initialise model
from sam_ml.models.classifier import RFC
model = RFC()

# use smac_search
best_hyperparam = model.smac_search(X, y, n_trails=20, cv_num=5, scoring="recall")
print(f"best hyperparameters: {best_hyperparam}")
```

# save model

You can save all models with the build-in _save_model_-method as a pickle file (see [documentation](https://docs.python.org/3/library/pickle.html)). Set the location for the pickle file with the parameter **path**. If `only_estimator: bool = True`, only the wrapped model will be saved and not the wrapper class object.

example:
```
# initialise model
from sam_ml.models.classifier import RFC
model = RFC()

# save model
model.save_model(path="rfc.pkl", only_estimator=False)
```

# load model

You can load every saved wrapper class object with the _load_-method in the Subclasses of the Classifier class (because the method is static). Set the location for the pickle file with the parameter **path**.

example (all versions are equal):
```
from sam_ml.models.classifier import RFC, LR

# version 1 (original wrapper class)
model1 = RFC.load_model(path="rfc.pkl")

# version 2 (other wrapper class)
model2 = LR.load_model(path="rfc.pkl")
```