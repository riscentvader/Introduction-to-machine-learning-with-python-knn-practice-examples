import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import mglearn
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X,y = mglearn.datasets.make_forge()
#mglearn.discrete_scatter(X[:,0],X[:,1],y)
#plt.legend(["class 0","class 1"],loc=4)
#plt.xlabel("첫번째 특성")
#plt.ylabel("두번째 특성")
#plt.show()

#mglearn.plots.plot_knn_classification(n_neighbors=1)
#mglearn.plots.plot_knn_classification(n_neighbors=3)
#plt.show()

X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=0)

clf = KNeighborsClassifier(n_neighbors=3)
clf.fit(X_train,y_train)
#print("테스트 세트 예측:",clf.predict(X_test))
testaccuracy = round(clf.score(X_test,y_test),2)
print("테스트 세트 정확도:",testaccuracy)

fig, axes = plt.subplots(1,4,figsize=(10,3))
for n_neighbors, ax in zip([1,3,9,26],axes):
    clf = KNeighborsClassifier(n_neighbors=n_neighbors).fit(X,y)
    mglearn.plots.plot_2d_separator(clf,X,fill=True,eps=0.5,ax=ax,alpha=.4)
    mglearn.discrete_scatter(X[:,0],X[:,1],y,ax=ax)
    ax.set_title("{} neighbors".format(n_neighbors))
    ax.set_xlabel("feature 0")
    ax.set_ylabel("feature 1")
axes[0].legend(loc=3)
plt.show()