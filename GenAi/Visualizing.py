# 2 Visulaizing data distributions for GenAi

import numpy as np
import matplotlib.pyplot as plt

data_grp1 = np.random.normal(loc=50, scale=15, size=500)
data_grp2 = np.random.normal(loc=200, scale=20, size=500)

plt.hist(data_grp1, label='Grp 1', color='green')
plt.hist(data_grp2, label='Grp 2', color='blue')

plt.title("Data Distribution")
plt.xlabel("Data Values")
plt.ylabel("Frequency")
plt.legend()
plt.show()

# loc -> mean(centre of distribution)
# scale -> standard deviation (spread of data)
# color -> number of samples
# Group 1 is centered near 50 with less spread, Group 2 near 200 with more spread.