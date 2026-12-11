#!/bin/sh
# ベースラインタグ v1.0.0-baseline を作成する（P0-03）。
# 安全確認: Git管理下であること／未コミット変更が無いこと／同名タグが無いこと／バックエンドのテストが通ること。
set -eu

TAG="v1.0.0-baseline"

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "エラー: Git リポジトリの中で実行してください。"; exit 1; }
cd "$(git rev-parse --show-toplevel)"

if [ -n "$(git status --porcelain)" ]; then
  echo "エラー: 未コミットの変更があります。コミットまたは退避してから再実行してください。"
  git status --short
  exit 1
fi

if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  echo "エラー: タグ $TAG は既に存在します（$(git rev-parse --short "$TAG^{commit}")）。"
  exit 1
fi

echo "現在のブランチ: $(git rev-parse --abbrev-ref HEAD)"
echo "HEAD: $(git rev-parse --short HEAD) $(git log -1 --pretty=%s)"
echo "既存のタグ:"; git tag --list | sed 's/^/  /'; [ -n "$(git tag --list)" ] || echo "  （なし）"

echo "バックエンドのテストを実行します..."
( cd backend && PYTHONPATH=src:examples python3 -m unittest discover -s tests )

git tag -a "$TAG" -m "Probsim baseline: see docs/environment.md for the verified environment"
echo "タグ $TAG を作成しました:"
git show --no-patch --format='  commit %h  %ad  %s' --date=short "$TAG^{commit}"
