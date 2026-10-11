from sklearn import ensemble, linear_model, tree

# モデル名（文字列）とインスタンスのマッピング辞書
models = {
    "decision_tree_gini": tree . DecisionTreeClassifier(criterion="gini", random_state=42),
    "decision_tree_entropy": tree . DecisionTreeClassifier(criterion="entropy", random_state=42),
    "rf": ensemble . RandomForestClassifier(n_estimators=100, random_state=42),
    "logistic_regression": linear_model . LogisticRegression(max_iter=1000, random_state=42),
}