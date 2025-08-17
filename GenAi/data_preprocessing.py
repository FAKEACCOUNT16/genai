# 1. Basic data preprocesssing for Gen Ai

import numpy as np #Handle arrays and numerical computations
from sklearn.preprocessing import MinMaxScaler # minmaxscalar -> scales the value between 0 & 1
import matplotlib.pyplot as plt #used for plotting


data = np.random.randint(0, 255, (10,5))  # (10,5) -> 10x5 matrix with random integers between 0-255
print("Here Rows are (10) i.e samples and Columns are (5) i.e features : ")
print("Original Data : \n", data)

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)
print("Scaled Data : \n", scaled_data)

#Min_Max_Scaler : It normalize the data so that the features have same scale (0-1) better for model to learn effectively
# fit_transform(data) : FIT -> learn min & max from each feature of data (col)
#                      TRANSFORM -> scale each value from 0 to 1    
#                      FORMULA ->
#                                x′=x​−xmin / ​xmax−xmin​​


# Where it is used in GENAI -> Preprocessing images, embeddings or tabular features before feeding them into GANS, VAEs and tranformers
