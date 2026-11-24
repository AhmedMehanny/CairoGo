# CairoGo - Practice questions (basic level)
These are the basics you are expected to understand. Use them to check yourself after each lab.

**B01 (EDA).** Why look at the data before training any model?

**B02 (EDA).** What is an exact duplicate row and why remove it?

**B03 (Cleaning).** hours_online_week = 999. What do you do and why?

**B04 (Cleaning).** Why can 'Sedan ' and 'sedan' break one-hot encoding?

**B05 (Split).** Why do we need a separate test set?

**B06 (Split).** Why stratify the split for a classification target?

**B07 (Split).** Why fit the scaler on the training set only?

**B08 (Missing).** Name two ways to fill missing numeric values and one risk.

**B09 (Missing).** When is a missing value itself useful information?

**B10 (Encoding).** Why one-hot instead of label encoding for vehicle_type?

**B11 (Encoding).** What does handle_unknown='ignore' protect you from?

**B12 (Scaling).** Which models need scaling: kNN, decision tree, logistic regression with gradient descent, MLP?

**B13 (Pipeline).** What does a scikit-learn Pipeline guarantee during cross-validation?

**B14 (LinReg).** Gradient descent and the normal equation give the same RMSE. Why use gradient descent at all?

**B15 (LinReg).** Learning rate too large: what do you see?

**B16 (LinReg).** MAE vs RMSE: which punishes big errors more?

**B17 (LinReg).** R2 = 0.8 means what?

**B18 (Metrics).** Precision vs recall in one sentence each.

**B19 (Metrics).** Why can accuracy mislead?

**B20 (Metrics).** What does ROC-AUC measure?

**B21 (Metrics).** What is log loss (cross entropy) and why use it?

**B22 (Threshold).** Why choose the threshold on validation and not on test?

**B23 (Threshold).** Changing the threshold from 0.5 to 0.3: what changes and what does not?

**B24 (CV).** Why use cross-validation to choose k in kNN?

**B25 (kNN).** Small k vs large k?

**B26 (NB).** What is the 'naive' assumption in Naive Bayes?

**B27 (Trees).** What does Gini impurity measure?

**B28 (Trees).** How do you stop a tree from overfitting?

**B29 (SVM).** What do C and gamma control in an RBF SVM?

**B30 (NN).** Why does a neural network need a non-linear activation?

**B31 (NN).** What does backpropagation compute?

**B32 (NN).** Training loss goes down, validation loss goes up. What is happening and what do you do?

**B33 (NN).** A bigger network is always better?

**B34 (NN).** Why did the neural network lose to a tree on tabular rule-like data?

**B35 (Clustering).** K-means vs hierarchical clustering?

**B36 (Clustering).** What does a high silhouette score mean?

**B37 (Clustering).** Why are clusters not the same as real classes?

**B38 (Topics).** What does a topic model give you?

**B39 (Leakage).** What is target leakage?

**B40 (Leakage).** A feature gives AUC 0.999 alone. First reaction?


## Broken pipelines: what is wrong?

**X01.**
```
scaler.fit(X)
X_train, X_test = train_test_split(X)
```

**X02.**
```
features = ['distance_km', 'cancel_reason', 'driver_rating']
```

**X03.**
```
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
# change parameters and repeat until the test score is best
```

**X04.**
```
X_train, X_test = train_test_split(trips, shuffle=True)  # trips over 3 months
```

**X05.**
```
df['vehicle_type'] = LabelEncoder().fit_transform(df['vehicle_type'])
model = LogisticRegression().fit(df[cols], y)
```

**X06.**
```
pred = model.predict(X_new)  # X_new has a new payment method 'instapay'
```
