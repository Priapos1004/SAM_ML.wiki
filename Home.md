**Welcome to the SAM_ML wiki!**

I will try to explain the different classes, functions, and features from sam_ml in this wiki.

# logging

You can set the log level of the sam_ml library with the environment variable `SAM_ML_LOG_LEVEL`. You have to set this before the first import of the sam_ml library. _(the default value is log level 'info')_

example:

```
import os
os.environ["SAM_ML_LOG_LEVEL"] = "debug"

from sam_ml.models import LR
```
