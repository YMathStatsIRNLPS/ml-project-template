import argparse
import os
import joblib
import pandas as pd
from sklearn import metrics

import config
import model_dispatcher


def run(fold, model):
    # 分割済みデータの読み込み (config . TRAINING_FILE を使用)
    df = pd.read_csv(config.TRAINING_FILE)

    # 1. カテゴリ変数 (Sex 列) を数値に変換 ( male:0, female:1 )
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # 2. 不要な列を除外して特徴量リストを作成
    features = [c for c in df.columns if c not in (
            "PassengerId",
            "Survived",
            "Name",
            "Ticket",
            "Cabin",
            "Embarked",
            "kfold")
    ]

    # 3. 数値列の欠損値を中央値 ( median ) で補填
    for col in features:
        df[col] = df[col].fillna(df[col].median())

    # 指定 fold で訓練データと検証データに分割
    df_train = df[df.kfold != fold].reset_index(drop=True)
    df_valid = df[df.kfold == fold].reset_index(drop=True)

    x_train = df_train[features].values
    y_train = df_train.Survived.values

    x_valid = df_valid[features].values
    y_valid = df_valid.Survived.values

    # model_dispatcher から指定されたモデルを取得
    clf = model_dispatcher.models[model]

    # モデルの学習実行 ( fit )
    clf.fit(x_train, y_train)

    # 検証データでの予測と精度評価
    preds = clf.predict(x_valid)
    accuracy = metrics.accuracy_score(y_valid, preds)
    print(f"Fold = {fold} | Model = {model} | Accuracy={accuracy:.4f}")

    # モデルファイルの保存
    os . makedirs(config.MODEL_OUTPUT, exist_ok=True)
    model_path = os.path.join(
        config.MODEL_OUTPUT, f"{model}_fold{fold}.bin"
    )
    joblib.dump(clf, model_path)


if __name__ == "__main__":
    parser = argparse . ArgumentParser()
    parser.add_argument(
        "--fold", type=int, required=True, help="Fold番号 (0-4)"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="model_dispatcherで定義したモデル名",
    )

    args = parser.parse_args()
    run(fold = args.fold, model = args.model)