import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import mglearn

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

X,y = mglearn.datasets.make_wave(n_samples=40)
#plt.plot(X,y,'o')
#plt.ylim(-3,3)
#plt.xlabel("feature")
#plt.ylabel("target")
#plt.show()

X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=0)
reg = KNeighborsRegressor(n_neighbors=3)
reg.fit(X_train,y_train)

print("테스트 세트 R^2: {:.2f}".format(reg.score(X_test,y_test)))

fig, axes = plt.subplots(1,3,figsize=(15,4))
line = np.linspace(-3,3,1000).reshape(-1,1) 
for n_neighbors, ax in zip([1,3,9],axes):
    reg = KNeighborsRegressor(n_neighbors=n_neighbors)
    reg.fit(X_train,y_train)
    ax.plot(line,reg.predict(line))
    ax.plot(X_train,y_train,'o',c=mglearn.cm2(0),markersize=8)
    ax.plot(X_test,y_test,'^',c=mglearn.cm2(1),markersize=8)
    ax.set_title(
        "{} neighbor(s)\n train score: {:.2f} test score: {:.2f}".format(
            n_neighbors,reg.score(X_train,y_train),reg.score(X_test,y_test)
        )
    )
    ax.set_xlabel("feature")
    ax.set_ylabel("target")
axes[0].legend(["model predictions","training data/target","test data/target"],loc="best")
plt.show()
