Here are some examples how to use the library. I hope this helps a bit :-)

# recommended usage

I recommend to use the _find_best_model_randomCV_-method to find the best model type for your problem/data. After this you can use the _randomCVsearch_- or _smac_search_-methods _(from Pipeline/Classifier class)_ to optimise the best model types even more.

## overview of model type performances

### binary classification

**precision optimisation of label 1 (underrepresented)**

This example is very relevant because a lot of real life use-cases have an underrepresented label that shall be predicted with a high precision _(e.g. who will not repay the loan?)_. Therefore, the underrepresented label will be upsampled _(here: RandomOverSampling)_. In the following code, we also scale the data because some model need normalised values _(here: StandardScaler)_.

```
# load data (replace with own data)
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
X, y = make_classification(n_samples=3000, n_features=4, n_classes=2, weights=[0.9], random_state=42)
X, y = pd.DataFrame(X, columns=["col1", "col2", "col3", "col4"]), pd.Series(y)
x_train, x_test, y_train, y_test = train_test_split(X,y, train_size=0.80, random_state=42)

# start modelling
from sam_ml.models.classifier import CTest

# initialise auot-ml class
ctest = CTest(models = "all", scaler = "standard", selector = None, sampler = "ros")

# start randomCVsearch with 5 configurations per model type and evaluate the best parameters
ctest.find_best_model_randomCV(x_train,y_train,x_test,y_test, scoring="s_score", avg="binary", pos_label=1, secondary_scoring="precision", strength=3, n_trails=5, cv_num=3)

# output results
score_df = ctest.output_scores_as_pd(sort_by=["s_score", "train_time"])
```

You can play around with **n_trails** _(number of configurations per model type to try)_, **cv_num** _(number of cross validation splits for evaluating each configuration)_, and **strength** _(prioritisation of precision compared to recall; the larger the value, the less will recall be considered)_ to find better models. You could also set **selector="kbest"** to use only the top 10 features in training and predicting.