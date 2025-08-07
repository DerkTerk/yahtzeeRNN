import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

csv = pd.read_csv("training_metrics.csv")
data = csv[["Episode", "Total Reward", "Total Score"]]
x = data["Episode"]
y = data["Total Reward"]
a = data["Total Score"]
n = data["Total Reward"].rolling(50).mean()
k = data["Total Score"].rolling(50).mean()


plt.scatter(x, n)
plt.scatter(x, k)
# plt.scatter(x, y)
# plt.scatter(x, a)

# x, y, a = np.array(x), np.array(y), np.array(a)
# b = np.polyfit(x, a, 1)
# j = np.poly1d(b)
# plt.plot(x, j(x), "g--")
# z = np.polyfit(x, y, 1)
# p = np.poly1d(z)
# plt.plot(x, p(x), "r--")
plt.show()
