# ML Project Template (Titanic Survival Prediction)

タイタニックの生存予測（Titanic: Machine Learning from Disaster）を題材とした、**実務における再利用性・拡張性・保守性**を意識して設計された機械学習プロジェクトの標準テンプレートです。

単一のJupyter Notebookで完結させるのではなく、役割ごとにスクリプトをモジュール化（`ml_src/` 構成）し、新たなプロジェクトやコンペティションにも容易に適用できる設計を採用しています。

---

## プロジェクト概要 (Project Overview)

本リポジトリは、機械学習エンジニアリングの実務開発プロセスに沿ったモジュール設計を行っています。

* **設定の一元管理**: パス、シード値、ハイパーパラメータを `ml_src/config.py` に集約
* **モデル評価の標準化**: `ml_src/create_folds.py` による Stratified K-Fold 交差検証データの生成
* **モデル定義の切り替え**: `ml_src/model_dispatcher.py` による複数アルゴリズムの動的呼び出し
* **学習と推論のパイプライン分離**: `ml_src/train.py` によるモデル学習・保存と `ml_src/inference.py` による推論・アンサンブルの独立化

---

## ディレクトリ構造 (Directory Structure)

```text
ml-project-template/
 ├── input/              # 入力データおよび出力生成物 (train.csv, test.csv, train_folds.csv, submission.csv)
 ├── ml_src/                # 実装スクリプト群（パイプラインモジュール）
 │   ├── config.py             # 設定・パス・ハイパーパラメータの一元管理
 │   ├── create_folds.py       # Stratified K-Fold によるデータ分割・`train_folds.csv` の作成
 │   ├── model_dispatcher.py   # 学習モデル（LightGBM, Random Forest等）の定義辞書
 │   ├── train.py              # モデルの学習実行・評価スコア算出・モデル保存 (.bin)
 │   └── inference.py          # 学習済みモデルを用いた推論および `submission.csv` の生成
 ├── models/             # 学習済みモデルの保存用フォルダ (.bin 形式)
 ├── notebooks/          # EDA（探索的データ分析）および試行錯誤用 Jupyter Notebook (.ipynb)
 ├── requirements.txt    # 依存ライブラリ一覧
 └── README.md           # プロジェクト説明書（本ファイル）
```

---

##  主な特徴と設計思想 (Features & Architecture)

### 1. 柔軟なモデルディスパッチャー設計 (`model_dispatcher.py`)
モデルの定義と学習ロジックを分離。`model_dispatcher.py` に新しいモデルを追加するだけで、学習スクリプト側を変更することなく異なるアルゴリズム（例: LightGBM, Random Forest, XGBoost）を柔軟に切り替えて実験可能です。

### 2. 再現性のあるデータ分割 (`create_folds.py`)
目的変数（生存フラグ）の比率を考慮した Stratified K-Fold 交差検証を採用。事前に Fold 番号を付与した `train_folds.csv` を生成することで、実験間でのデータ分割のズレをなくし、再現性を担保します。

### 3. モデルArtifactの管理 (`models/`)
各 Fold で学習されたモデルオブジェクトを `.bin` 形式で `models/` ディレクトリに自動保存します。

---

##  実行手順 (Getting Started)

### 1. 環境構築

```bash
# リポジトリのクローン
git clone https://github.com/YMathStatsIRNLPS/ml-project-template.git
cd ml-project-template

# 仮想環境の作成・有効化 (Windows VS Code環境)
python -m venv venv
.\venv\Scripts\activate

# 依存ライブラリのインストール
pip install -r requirements.txt
```

### 2. データ分割 (Create Folds)

`input/train.csv` から Stratified K-Fold を適用した `train_folds.csv` を作成します。

```bash
python -m ml_src.create_folds
```

### 3. モデルの学習 (Training)

指定したモデル名（例: `rf` や `lgb`）で交差検証学習を実行し、モデルを `models/` に保存します。

```bash
python -m ml_src.train --model randomforest
```

### 4. 推論と提出ファイルの作成 (Inference)

保存された全 Fold の学習済みモデルを読み込み、テストデータに対する予測値をアンサンブルして `input/submission.csv` を出力します。

```bash
python -m ml_src.inference
```

---

## 今後の拡張予定 (Future Improvements)

現在はベースとなるテーブルデータ分類（Titanic）のモジュール構成を実装済み。
2027年1月以降、以下の「エンジニアリング品質の強化」「タスク別テンプレートの階層化」「業務自動化・Webアプリ連携」の3軸で順次拡張・ポートフォリオ拡充を行う予定。
（今後も軸が追加の可能性あり。）

### 1. 技術・MLOps面の強化 (Engineering & MLOps)
- [x] **ベースパイプラインの構築**: `ml_src/` によるモジュール分割と再現性のある学習・推論基盤の実装
- [ ] **特徴量エンジニアリングのモジュール化 (優先度：高)**: `ml_src/features.py` の追加による前処理の標準化
- [ ] **CI/CD パイプライン (優先度：中)**: GitHub Actions を用いたコード品質チェック（`flake8` / `black`）の自動化
- [ ] **実験管理ツールの導入 (余力に応じて順次導入)**: 初期は標準ロギング・JSON保存で管理し、段階的に MLflow / Weights & Biases によるパラメータ・スコア追跡へ移行

### 2. タスク別テンプレートの階層化 (Expansion Roadmap)
実務・案件対応力を高めるため、リポジトリ全体をタスク別の階層構造へとリファクタリング・機能拡張する予定。（今後も追加予定。）
- [ ] **`01_tabular_titanic/`**: 現在のテーブルデータ・分類パイプラインの整理（`features.py` 追加・再現性強化）
- [ ] **`02_time_series/`（時系列解析 ver）**: SARIMA、LightGBM、移動平均ベースライン、時間軸リーク防止設計の実装
- [ ] **`03_information_retrieval/`（情報検索 IR ver）**: 転置インデックス構築、ランキング評価指標を含む検索パイプラインの実装
- [ ] **`04_nlp/`（自然言語処理 NLP ver）**: テキスト前処理、分類モデル、ワードクラウド可視化およびXAI（LIME等）の実装

### 3. 業務自動化・Web/GUIアプリケーション群 (Automation & Web Apps)
上記の機械学習テンプレート群とあわせ、実務の業務効率化や日常的な使いやすさを重視した実用ツール・Webアプリ群を別リポジトリ（または独立した作品群）として公開・連携する予定。

👉 **作品集リポジトリはこちら**: **[python-automation-and-apps](https://github.com/YMathStatsIRNLPS/practical-apps-portfolio)**

- [ ] **AI音声処理・文字起こし自動化**: `faster-whisper` を用いた高精度な音声文字起こしおよびテキスト整形パイプライン
- [ ] **ビジネス業務自動化**: PythonによるOutlookメールの自動作成・送信および定型データ処理の自動化ツール
- [ ] **カスタマイズ型ポモドーロタイマー**: 作業時間・BGM・背景画像を自由に変更可能な集中支援Webアプリ
- [ ] **多機能 筋トレ・カロリー計算アプリ**: 消費カロリー計算や運動記録・可視化を行うヘルスケアアプリ
