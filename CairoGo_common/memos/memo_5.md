# Memo 5 - "Keep the simple model"
**From:** Support Director   **To:** Data team
Naive Bayes gets accuracy close to the SVM and it is simpler, so keep it for the complaint auto-reply. Very bad reviews are rare anyway.
**Compute (`reviews_labelled`, 3-fold stratified CV, random_state 0; NB = MultinomialNB(alpha=0.5) on counts, English stop words, min_df=3, 30000 features; SVM = LinearSVC(C=0.3, class_weight="balanced") on sublinear TF-IDF, min_df=3, 30000 features):** a "complaint" is a review whose true label is Bad or Very bad. e1 = NB recall of complaints (a complaint counts as caught if predicted Bad or Very bad); e2 = same for the SVM; e3 = SVM accuracy minus NB accuracy.
