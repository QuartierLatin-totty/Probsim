# 検証環境（ベースライン）

記録日: 2026-12-11（検証実施: 2026-12-10 UTC）　対応する管理タスク: P0-03

このドキュメントは、Probsim のベースライン（`v1.0.0-baseline`）で動作を確認した環境を記録します。
「宣言されているサポート範囲」と「実際に検証した環境」は別物です。下の表の「検証済み」だけが確認済みの範囲です。

## ベースラインの識別

Git リポジトリが無い状態で調査したため、調査対象は次のアーカイブの SHA-256 で識別しました。
Git 管理を開始した後は、このコミットに `v1.0.0-baseline` タグを付けて固定します（手順は末尾）。

| 対象 | SHA-256 |
|---|---|
| 提供された files.zip（README・資料・ソース一式を含む外側のアーカイブ） | `52db29aaaf1e0d298854acc0b58a7dc41f0115e1c0da06541d0ff3370063c190` |
| その中の probsim.zip（プロジェクト本体） | `2bc84cf66a56b2bd2a1209f87d6fd6ea9cf0c4295b4626ba4d72d0ce1860ac5d` |

## 検証環境

| 項目 | 検証したバージョン | 備考 |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS（Linux 6.18.44, x86_64） | 他のOS（macOS・Windows）は未検証 |
| Python | 3.12.3 | 宣言: `>=3.10`。3.10・3.11・3.13 は未検証 |
| NumPy | 2.5.4 および 2.5.5 | 宣言: `>=1.26`。1.26 系は未検証（下の注記を参照） |
| Flask | 3.1.3（Werkzeug 3.1.9） | 宣言: `>=3.0` |
| SciPy | 1.18.1 | テスト用（`[dev]` extras）。未導入だと一部テストが skip される |
| Numba / llvmlite | 0.68.1 / 0.50.0 | 任意（`[fast]` extras）。2026-12-26 に NumPy 2.5.4・2.5.5 で確認（P3-04）。Windows はテスト通過（2026-12-27、利用者の環境。版は未記録）。macOS は未検証 |
| pytest | 9.2.0 | テスト用（`[dev]` extras） |
| gunicorn | 27.0.1 | 本番起動の動作確認に使用（`[prod]` extras） |
| Node.js | 22.23.5 | 他のバージョンは未検証 |
| npm | 10.9.9 | |
| Vite | 5.4.21 | `package.json` は `^5.4.10` |
| React / React DOM | 18.3.1 | |
| Recharts | 2.15.4 | 2.x 系は npm から非アクティブ版と警告される |
| @vitejs/plugin-react | 4.7.0 | |
| ブラウザ（任意の確認用） | Chromium 158.0.8127.107（Playwright 1.63.0, headless） | 開発サーバー経由のスモーク確認のみ |

### 注記

- **ロックファイルが無い**ため、依存は「インストールした時点の最新（範囲内）」になります。
  実際に、クリーン環境での再構築では NumPy が 2.5.5 になりました（最初に検証した環境は 2.5.4）。
  バックエンドの 61 件は **NumPy 2.5.4 と 2.5.5 のどちらでも全て通過**しました。
- `frontend/package-lock.json` は、提供されたアーカイブには含まれていません。`npm install` が新規に生成したものです。
  フロントのビルド成果物のハッシュは、実行のたびに一致するとは限りません（JS サイズは約 579 kB / gzip 約 164 kB）。
- 依存の固定は別タスク（P0-07）で行います。

## この環境の再現手順（確認済み）

クリーンな作業ディレクトリに展開し、README の手順どおりに構築して確認しました（2026-12-10）。

```bash
# バックエンド
cd backend
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
PYTHONPATH=src python -m unittest discover -s tests   # 61 tests, OK
pytest -q                                             # 61 passed

# フロントエンド
cd ../frontend
npm install
npx vite build                                        # ビルド成功
```

結果: バックエンド 61 件すべて通過（unittest・pytest とも）。フロントエンドのビルド成功。

## ベースラインのタグ付け手順

Git 管理下のコミットに対して、リポジトリのルートで実行します。
このドキュメントを含むコミットにタグを付けると、タグの内容と環境の記録が一致します。

```bash
git add docs/environment.md README.md scripts/tag_baseline.sh
git commit -m "docs: record baseline verification environment (P0-03)"
sh scripts/tag_baseline.sh        # 未コミット変更・既存タグの確認、テスト実行、タグ作成まで行う
git push origin v1.0.0-baseline   # リモートに共有する場合のみ
```
