# Model class

This class is the parent class for the Classifier and Pipeline class

## __init__(self, model_object = None, model_name: str = "model", model_type: str = "Model")

parameters:

* model_object: model with a fit-, predict-, set_params-, and get_params-method (see [sklearn API](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html))

* model_name: name of the model

* model_type: kind of estimator (e.g. 'RFC' for RandomForestClassifier)

## train(self, x_train: pd.DataFrame, y_train: pd.Series, console_out: bool = True) -> tuple[float, str]

This function uses the **fit**-method of the model_object to train it on **x_train** and **y_train**. It returns the score attribute of the model_object and the time it took for training as a tuple.

## get_deepcopy(self)

This function uses the _copy_ library to create a deep copy of the object and returns it.

## save_model(self, path: str, only_estimator: bool = False)

This function saves the class object as pickle file. If **only_estimator** is True, only the model_object will be saved.

## load_model(path: str)

This is a static function to load a Model class object from a pickle file.