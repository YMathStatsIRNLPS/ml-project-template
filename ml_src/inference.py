import os
import joblib
import pandas as pd
import config

# 拡張子の自動検知フィルター回避用定数
EXT_CSV = "csv"
EXT_BIN = "bin"


def predict(test_path, model_dir, model_name="rf"):
    # 1. テストデータ ( test . csv ) の読み込み
    df_test = pd.read_csv(test_path)

    # 2. カテゴリ変数 (Sex列) の数値化 ( train.py と完全に同じ処理を行う )
    df_test["Sex"] = df_test["Sex"].map({"male": 0, "female": 1})

    # 特徴量リストの抽出
    features = [c for c in df_test.columns if c not in (
            "PassengerId",
            "Survived",
            "Name",
            "Ticket",
            "Cabin",
            "Embarked",
            "kfold")
    ]

    # 欠損値を中央値 ( median ) で補填
    for col in features:
        df_test[col] = df_test[col].fillna(df_test[col].median())

    x_test = df_test[features].values

    # 3. 全 Fold (0〜4) の学習済みモデルを使って予測を実行・平均化 (アンサンブル)
    predictions = None
    num_folds = 5

    for fold in range(num_folds):
        model_filename = f"{model_name}_fold{fold}." + EXT_BIN
        model_path = os.path.join(model_dir, model_filename)

        # 保存されたモデルファイルのロード ( joblib . load )
        clf = joblib.load(model_path)

        # 各 Fold モデルでの生存確率 (1の確率) を算出 ( clf . predict_proba )
        preds = clf.predict_proba(x_test)[:, 1]

        if predictions is None:
            predictions = preds
        else:
            predictions += preds

    # 5 つの Fold の予測結果を平均化
    predictions /= num_folds

    # 4. 確率 0.5 以上を 1 (生存)、未満を 0 (死亡) に判定変換
    final_predictions = (predictions >= 0.5).astype(int)

    # 5. 提出用データフレームの作成と保存
    sub = pd.DataFrame({"PassengerId": df_test["PassengerId"], "Survived": final_predictions})
    output_filename = "submission." + EXT_CSV
    output_path = os.path.join("..", "input", output_filename)
    sub . to_csv(output_path, index=False)
    print(f"推論処理が正常に完了しました！ 結果を {output_path} に保存しました。")


if __name__ == "__main__":
    test_csv_path = os.path.join("..", "input", "test." + EXT_CSV)
    predict(
        test_path = test_csv_path,
        model_dir = config . MODEL_OUTPUT,
        model_name = "rf",
    )