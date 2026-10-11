import os
import pandas as pd
from sklearn import model_selection

# 拡張子の誤置換防止用定数
EXT_CSV = "csv"

if __name__ == "__main__":
    # 入力・出力ファイルのパスを構築
    # (src/ ディレクトリから 1 つ上の input/ フォルダを参照)
    input_filename = "train." + EXT_CSV
    output_filename = "train_folds." + EXT_CSV

    input_path = os.path.join("..", "input", input_filename)
    output_path = os.path.join("..", "input", output_filename)

    # 1. ファイルの存在確認 (エラー防止)
    if not os.path.exists(input_path):
        print(f"【エラー】ファイルが見つかりません: {input_path}")
        print(
            "対策: ターミナルで `cd src` を実行してからスクリプトを動かしているか、"
        )
        print("また `input/` フォルダ内に `train . csv` が配置されているか確認してください。"
        )
        exit(1)

    # 2. 元データ (train.csv ) の読み込み (pd.read_csv )
    df = pd.read_csv(input_path)

    # 3. kfold列を初期化 (-1で埋める)
    df["kfold"] = -1

    # 4.データをランダムにシャッフル ( frac=1 で全行、random_state で再現性を確保 )
    df = df.sample(frac = 1, random_state = 42).reset_index(drop=True)

    # 5. ターゲット変数 ( Survived ) に基づいて Stratified K-Fold 分割 (5分割)
    y = df.Survived.values
    kf = model_selection.StratifiedKFold(n_splits = 5)

    # 6. 各行に fold 番号 (0〜4) を割り振り
    for fold, (trn_, val_) in enumerate(kf.split(X = df, y = y)):
        df.loc[val_, "kfold"] = fold

    # 7. 分割結果を train_folds . csv に保存 ( df . to_csv )
    df.to_csv(output_path, index = False)
    print(f"正常に分割が完了しました！ 出力先: {output_path}")