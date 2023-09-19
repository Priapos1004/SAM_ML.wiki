**Welcome to the SAM_ML wiki!**

I will try to explain the different classes, functions, and features from sam_ml in this wiki.

# global variables

You have to set the global variables before the first import of the **sam_ml** library if you want to use them.

## logging

You can set the log level of the sam_ml library with the environment variable `SAM_ML_LOG_LEVEL`. _(the default value is log level 'info')_

example:

```
import os
os.environ["SAM_ML_LOG_LEVEL"] = "debug"

from sam_ml.models.classifier import LR
```

## n_jobs

Some functions in sklearn like crossvalidate and also some models like RandomForestClassifier have a parameter **n_jobs** for parallel running. In sam_ml, this is set to _"-1"_ (use all capacity) as default. You can change it with the global variable `SAM_ML_N_JOBS`. Possible values are _"-1"_, _"none"_ (no parallelisation), or _"\<positiv integer\>"_ (for number of workers).

example:

```
import os
os.environ["SAM_ML_N_JOBS"] = "-1"

from sam_ml.models.classifier import LR
```

_NOTE: this was added because of some issues with the **n_jobs** parameter on a windows virtual machine._

## sounds_on

The functions in the class `CTest` make a microwave-finish-sound when they trained the model so that the DataScientist knows that they are finished if he/she/it is doing something else in the train time. In sam_ml, this is set to "True" (make sound) as default. You can change it with the global variable `SAM_ML_SOUND_ON`. Possible values are _"True"_ and _"False"_.

example:

```
import os
os.environ["SAM_ML_SOUND_ON"] = "True"

from sam_ml.models.classifier import LR
```

_NOTE: this was added because of some issues when the running machine has no audio output (e.g. GitHub actions)._

## scoring variables

The following global variables are for setting the scoring parameters at the start of your code so that you do not have to worry about setting the parameters in every function. The values can be the following:

- `SAM_ML_AVG` has to be 'none', 'micro', 'macro', 'binary', or 'weighted'

- `SAM_ML_POS_LABEL` has to be '-1' or a string of an integer greater or equal 0

- `SAM_ML_SCORING` has to be 'precision', 'recall', 'accuracy', 's_score', or 'l_score'

- `SAM_ML_SECONDARY_SCORING` has to be 'none', 'precision' or 'recall'

- `SAM_ML_STRENGTH` has to be a string of a integer greater-equal 1

example:

```
import os
os.environ["SAM_ML_AVG"] = "macro"
os.environ["SAM_ML_POS_LABEL"] = "-1"
os.environ["SAM_ML_SCORING"] = "s_score"
os.environ["SAM_ML_SECONDARY_SCORING"] = "none"
os.environ["SAM_ML_STRENGTH"] = "3"

from sam_ml.models.classifier import LR
```

# scoring

In the library are different metrics used for evaluating models. The parameters used for this are the following:

* scoring: str --- parameter to define scoring (e.g. which score to use to optimise hyperparameters)
* avg: str --- how shall the average of precision and recall be calculated (e.g. "micro", "weighted", "binary")
* pos_label: int or str --- which class to priorities
* secondary_scoring: str --- weights the scoring (only for scoring='s_score'/'l_score') _(see below)_
* strength: int --- higher weight for the preferred secondary_scoring/pos_label (only for scoring='s_score'/'l_score') _(see below)_

and the scores are **accuracy**, **precision**, **recall**, **s_score**, and **l_score**.

**NOTE:** You can also just ignore **avg**/**pos_label**/**secondary_scoring**/**strength** and just use **scoring** with _precision_/_recall_/_accuracy_.

## advanced scoring with s_score/l_score

In addition to the "normal" metrics, the library also uses two scores `s_score` and `l_score` which help to improve the search for good models in hyperparameter search and finding the best model. **Core idea:**

* **secondary_scoring** and **pos_label** to priorities metrics/classes in optimization
* **strength** to set how much the priorization is compared to scores in all the other metrics/classes
* always includes all metrics/classes and punishes really bad scores in one metric/class

Both scores uses a function that is applied to precision and recall (rescales values) and afterwards the precision and recall of the different classes are multiplied (potentiated with **strength** parameter for class **pos_label** and metrics **secondary_scoring**).

* s_score function: $s(x) = \sqrt{\frac{1}{{1 + \exp\left(12\cdot(0.5-x)\right)}}}$
* l_score function: $l(x) = 1 - \left(0.5 - 0.5\cdot\cos\left((x-1)\cdot\pi\right)\right)^4$

**possible values:**

* secondary_scoring:
  * None: no preference between precision and recall
  * 'precision': take precision more into account
  * 'recall': take recall more into account
* pos_label:
  * pos_label > 0: take <secondary_scoring> in class <pos_label> more into account
  * pos_label = -1: handle all classes the same
* strength: higher strength means a higher weight for the preferred **secondary_scoring**/**pos_label**

**example:** I want to optimise _precision_ in class 2 (classes 0, 1, 2, 3) and also not lose to much _recall_ in optimisation (prevent 100% _precision_ and 0.01% _recall_).

```
scoring = "s_score"
pos_label = 2
secondary_scoring = "precision"
strength = 4
```

Now I can play around with **strength** to priorities _precision_ stronger or less. (the **avg** parameter does not affect _s_score_ and _l_score_, but it is relevant for the calculation of the precision and recall scores in the results (e.g. **avg="macro"** can lead to misinterpretation of the results if the models perform in some classes very well and the other classes not a bit)).