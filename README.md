# ML Project Template (Titanic Survival Prediction)

このリポジトリは、機械学習プロジェクトの標準的なディレクトリ構造（src/ 構成）と、Stratified K-Fold 交差検証を用いたモデル学習・推論パイプラインのテンプレートです。

## ディレクトリ構造

```text
ml-project-template/
 ├── input/              # 入力データ・結果出力 (train.csv, test.csv, train_folds.csv, submission.csv)
 ├── src/                # 実行スクリプト群
 │   ├── config.py             # 設定・パス一元管理
 │   ├── create_folds.py       # Stratified K-Fold データ分割
 │   ├── model_dispatcher.py   # モデル定義辞書
 │   ├── train.py              # モデル学習・保存 (.bin)
 │   └── inference.py          # 推論・提出ファイル作成
 ├── models/             # 学習済みモデル保存用フォルダ (.bin)
 ├── notebooks/          # EDA・試行錯誤用 Jupyter Notebook (.ipynb)
 ├── requirements.txt    # 依存ライブラリ一覧
 └── README.md           # プロジェクト説明書