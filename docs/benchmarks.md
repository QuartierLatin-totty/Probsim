# ベンチマーク（P3-01）

性能を「印象」ではなく数値で判断するための測定一式です。`backend/benchmarks/bench.py` が代表的な実験を実行し、
所要時間とメモリを測ります。結果の読み方と、現時点のベースラインをここに記録します。

## 使い方

`backend` フォルダで実行します。環境変数の設定は不要で、PowerShell・cmd・bash で同じコマンドが使えます。

```powershell
cd backend
python benchmarks/bench.py                                   # quick（約10秒）
python benchmarks/bench.py --tier standard                   # quick + standard（約1〜2分）
python benchmarks/bench.py --tier heavy                      # さらに上限付近の重いケース（数分）
python benchmarks/bench.py --cases Q05,S08 --repeat 5        # ケースを指定
python benchmarks/bench.py --tier standard --out benchmarks/results/before.json
python benchmarks/bench.py --tier standard --compare benchmarks/results/before.json   # 変更後に比較
```

| tier | 内容 | 目安 |
|---|---|---|
| quick | UIで人が行う大きさの実験（API経由を含む） | 約10秒 |
| standard | 数秒までの実験（100万試行、n=1000×20万試行 など） | 約1〜2分 |
| heavy | 2億要素（P3-02 より前の受付上限 max_work）付近。gunicornの既定30秒を超えるケースを含む | 約2分 |

出力の列: `best s`（最短の実行時間）、`median s`、`Melem/s`（1秒あたりの処理要素数。`work_per_trial × trials` を時間で割った値）、
`peak MB`（tracemallocで測ったNumPy配列のピーク。プロセス全体のメモリではない）。

## 読み方の注意

- **絶対値は環境で変わります。** 同じ種類のクラウド環境でも、インスタンスが違うと約2倍の差が出ました（Markovの上限ケースが114秒と55秒）。
  比較は **同じマシンで、変更の前後を続けて** 測り、比（`vs base`）で見てください。
- **CIの合否判定には使いません**（共有ランナーはノイズが大きい）。変更の前後で手動で `--compare` します。`--fail-on-regression` を付けると、しきい値（既定20%）を超えて遅くなったケースで終了コード1になります。
- 測定は `Experiment.run`（API経由のケースはHTTPの手前までのFlaskテストクライアント）です。ネットワークとブラウザの時間は含みません。
- 結果キャッシュが答えないよう、API経由のケースは呼び出しごとにseedを変えています。

## ベースライン（2026-12-14、`v1.0.0-baseline` + 再現性のブロック化後の `main`）

測定環境: `Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39`、`Intel(R) Xeon(R) Processor @ 2.10GHz`（論理CPU 1）、Python 3.12.3、NumPy 2.5.4、RNGレイアウト `pcg64-block-v2`。
**CPUが1つだけの環境のため、並列化の効果はこの表からは分かりません。**
ファイル: `backend/benchmarks/baselines/linux-xeon2.1ghz-1cpu-numpy2.5.4-v2.json`

| id | ケース | best s | Melem/s | peak MB |
|---|---|---:|---:|---:|
| Q01 | iid normal, mean (UI default) | 0.0070 | 42.8 | 2.6 |
| Q02 | iid normal, mean, through the API | 0.0080 | 37.6 | 2.7 |
| Q03 | iid exponential, variance | 0.0579 | 86.3 | 32.7 |
| Q04 | without replacement N=1000, sum | 0.2011 | 109.4 | 16.2 |
| Q05 | Markov 2 states, count (small) | 0.0304 | 19.8 | 16.6 |
| Q06 | Markov 3 numeric states, mean | 0.0397 | 75.5 | 10.9 |
| Q07 | Markov 2 states, count, through the API | 0.0284 | 21.1 | 16.6 |
| S01 | iid normal, mean, 1M trials | 0.4566 | 65.7 | 32.0 |
| S02 | iid normal, mean, n=1000 x 200k (2e8 elements, the admission limit) | 2.6717 | 74.9 | 17.8 |
| S03 | iid normal, median, n=1000 x 200k | 5.4425 | 36.8 | 33.7 |
| S04 | iid Poisson, sum, n=100 x 500k | 1.9790 | 25.3 | 36.0 |
| S05 | without replacement N=1000, n=500 x 100k | 1.2044 | 124.5 | 16.9 |
| S06 | without replacement N=1e6, n=100 x 100 | 1.4024 | 71.3 | 16.0 |
| S07 | Markov 2 states, n=1000 x 4,000 | 0.1607 | 49.8 | 16.1 |
| S08 | Markov 2 states, n=10,000 x 1,000 | 0.7976 | 25.1 | 16.8 |
| S09 | Markov 10 states, n=1000 x 2,000 | 0.1539 | 130.0 | 3.3 |
| S10 | Markov 2 states, n=100,000 x 10 (long paths, few trials) | 0.5020 | 4.0 | 16.5 |
| H01 | Markov 2 states, n=100,000 x 100 | 5.5240 | 3.6 | 24.0 |
| H02 | Markov 2 states, n=100,000 x 700 (longer than gunicorn's 30 s) | 38.5138 | 3.6 |  |
| H03 | Markov 2 states, n=100,000 x 1,000 (at the admission limit) | 55.2653 | 3.6 |  |

読み取れること:

- 同じ `work`（要素数）あたりの処理速度は、生成器と形状で大きく変わります。iid正規 約65〜75 Melem/s、非復元抽出 約70〜125 Melem/s、
  **Markov は 4〜130 Melem/s**（経路が長く試行が少ないほど遅い。`S10`・`H01`〜`H03` は約4）。
  現行の受付上限（`max_work`）は要素数だけで判定するため、上限内の入力でも実行時間が **約2.7秒（iid平均）・約5.4秒（iid中央値）から約55秒（Markov）まで** 広がります。
- Markov（`H01`〜`H03`）は上限ぎりぎり（H03）で約55秒かかり、gunicornの既定タイムアウト（30秒）を超えます。

## Markov カーネル導入の前後比較（P3-04、2026-12-26）

同じマシン（Xeon 2.10GHz、論理CPU 1、Python 3.12.3、NumPy 2.5.4、Numba 0.68.1）で続けて測った最短時間（秒）。
「前」は `main`（4e46fc0）。**結果はビット単位で同一**です。上の基準値（JSON）は Numba を使わない経路のものです。
`bench.py` はどちらの経路で測ったかを出力と JSON（`environment.markov_kernel`）に記録します。

| id | ケース | 前 | 後（Numba） | 前÷後 | 後（NumPy 版） |
|---|---|---:|---:|---:|---:|
| Q05 | Markov 2 states, count (small) | 0.0321 | 0.0052 | 6倍 | 0.0359 |
| Q06 | Markov 3 numeric states, mean | 0.0444 | 0.0087 | 5倍 | 0.0478 |
| Q07 | Markov 2 states, count, through the API | 0.0337 | 0.0069 | 5倍 | 0.0383 |
| S07 | n=1000 x 4,000 | 0.1544 | 0.0255 | 6倍 | 0.1632 |
| S08 | n=10,000 x 1,000 | 0.7257 | 0.0637 | 11倍 | 0.8160 |
| S09 | 10 states, n=1000 x 2,000 | 0.1112 | 0.0133 | 8倍 | 0.1340 |
| S10 | n=100,000 x 10 | 0.4297 | 0.0106 | 41倍 | 0.4789 |
| H01 | n=100,000 x 100 | 5.80 | 0.087 | 67倍 | 4.06 |
| H02 | n=100,000 x 700 | 36.58 | 0.556 | 66倍 | 28.84 |
| H03 | n=100,000 x 1,000（上限） | 53.84 | 0.817 | 66倍 | 43.93 |

- NumPy 版の列は 1 回の計測です。Q05・Q06・S07・S09・S10 を `main` と交互に測り直すと、比は 0.86〜1.10 倍で、一貫した劣化はありません。
- peak MB は前後でほぼ同じです（差は 0.5 MB 以内）。
- 暖機（起動時）: キャッシュなし約 0.4 秒、あり約 0.3 秒（大半は Numba の import）。
- gunicorn（1 ワーカー、Numba）で上限の実験を HTTP で実行すると、HTTP 200 で約 1.0 秒でした。
- Numba が無い環境では、上限付近の Markov は引き続き gunicorn の 30 秒を超えます（締切・キャンセルは P3-03）。

## 参考: Markovの時間ループをコンパイルした試作との比較（リポジトリには入っていません）

Markovの遷移計算だけを Numba でコンパイルした使い捨ての試作（乱数の引き方は同じで、**結果はビット単位で同一**。既存のテスト160件が全て通過）を、
同じマシンで同じハーネスで測った結果です。設計判断は `docs/adr/0002-compute-architecture.md`。

| id | ケース | ベースライン s | 試作 s | 速度比 | peak MB |
|---|---|---:|---:|---:|---|
| Q05 | Markov 2 states, count (small) | 0.0304 | 0.0094 | **3.2倍** | 16.6 → 24.1 |
| Q06 | Markov 3 numeric states, mean | 0.0397 | 0.0144 | **2.8倍** | 10.9 → 16.1 |
| Q07 | Markov 2 states, count, through the API | 0.0284 | 0.0122 | **2.3倍** | 16.6 → 24.1 |
| S07 | Markov 2 states, n=1000 x 4,000 | 0.1607 | 0.0341 | **4.7倍** | 16.1 → 24.1 |
| S08 | Markov 2 states, n=10,000 x 1,000 | 0.7976 | 0.0842 | **9.5倍** | 16.8 → 24.8 |
| S09 | Markov 10 states, n=1000 x 2,000 | 0.1539 | 0.0159 | **9.7倍** | 3.3 → 4.9 |
| S10 | Markov 2 states, n=100,000 x 10 (long paths, few trials) | 0.5020 | 0.0129 | **38.9倍** | 16.5 → 24.0 |
| H01 | Markov 2 states, n=100,000 x 100 | 5.5240 | 0.1057 | **52.3倍** | 24.0 → 32.0 |
| H02 | Markov 2 states, n=100,000 x 700 (longer than gunicorn's 30 s) | 38.5138 | 0.7233 | **53.2倍** |  → 32.0 |
| H03 | Markov 2 states, n=100,000 x 1,000 (at the admission limit) | 55.2653 | 1.0399 | **53.1倍** |  → 32.0 |

JITコンパイルの初回コスト: 最初のMarkov実行が約0.26秒（コンパイル結果をディスクに保存した2回目以降のプロセス）〜約0.48秒（初回）増えます。

## 実行時間モデルの精度（P3-02、2026-12-27）

受付は要素数（`max_work`）ではなく予測秒数（`Limits.max_seconds`、20 秒）で判定します。係数は
`service/time_coefficients.py`、再較正と検証は `benchmarks/calibrate.py`（手順は `backend/README.md`）。

| 対象（Xeon、論理CPU 1、NumPy 2.5.4、Numba 0.68.1） | 予測と実測の比の最大 |
|---|---:|
| `--verify` の検証ケース、Numba 版 | 1.39 |
| `--verify` の検証ケース、NumPy 版 | 1.59 |

0.1 秒未満の時間は 0.1 秒として比べます（受付の判定に影響しないため）。予測が 40 秒を超えるケースは実測しません。
別のマシンでは係数が合いません。実例: Windows の利用者の環境で、上の既定の係数のまま `--verify` すると最大 3.13 倍
（40 ケース中 13 ケースが 2 倍超、すべて過小予測）でした。稼働環境で `--out` により較正し、
`PROBSIM_TIME_COEFFICIENTS` で指定してください。

## 同時実行の負荷試験（P4-01）

`python benchmarks/loadtest.py --url http://127.0.0.1:5000 --heavy 4` は、動いているサーバーに重い実験を同時に送り、その間の小さな実験の待ち時間を表示します。
試験用のサーバーに対してだけ実行してください。結果と判断は `docs/adr/0003-execution-model.md`。
