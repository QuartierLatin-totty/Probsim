# ADR 0001: 再現性の方針 ― 固定論理ブロックによるRNG分割

- 状態: **承認済み（D1〜D6 を 2026-12-11 に承認）／P2-02 で実装**　対応する管理タスク: P2-01（設計）／P2-02（実装）
- 作成日: 2026-12-11　対象ベースライン: `v1.0.0-baseline`（`97d6e73`）
- 実装結果と設計からの差分は第8章を参照。

## 1. 目的と保証したい性質

同じ **実験条件・seed・RNGレイアウト** であれば、サーバーの `chunk_elements`、処理順、並列度、
再実行の範囲分割が変わっても、シミュレーション結果が **ビット単位で** 変わらないこと。

## 2. 現状の調査結果（原因分析）

調査対象は `core/experiment.py`、`core/results.py`、`core/analysis.py`、`service/experiment_service.py`、
各生成器、既存テスト。確認できた事実は次のとおりです。

| # | 事実 | 場所 |
|---|---|---|
| 1 | RNGは「処理チャンク」ごとに作られる。`SeedSequence(seed, spawn_key=(chunk_index,))` ＋ 明示的な `PCG64`。乱数列の単位と処理単位が同一。 | `Experiment._rng` |
| 2 | チャンクの大きさは `chunk_size = max(1, min(trials, chunk_elements // work_per_trial(n)))`。つまり **サーバー設定** `chunk_elements`、**試行数** `trials`、生成器の **`work_per_trial`** の3つに依存する。 | `Experiment.chunk_size` |
| 3 | `trial(index)` は `divmod(index, chunk_size)` でチャンクを特定する。したがって run と trace で `chunk_size` が違うと別の試行が返る。 | `Experiment.trial` |
| 4 | 要約値（平均・分散・std・mcse・95%CI）はチャンクごとの `RunningMoments` を併合して計算する。**yが同一でも併合順で浮動小数点の丸めが変わる**。 | `Experiment.run`, `summarize` |
| 5 | キャッシュキー（`canonical`）は generator・statistic・n・trials・seed・examples・engine版のみ。chunk設定も乱数レイアウトも含まない。meta には `chunk_size` が出るが、spec や trace 要求には入らない。 | `ExperimentRequest.canonical`, `run` |
| 6 | 既存の再現性テストは「分布が同じ」「`assertAlmostEqual(places=12)`」で、ビット一致を検証していない。`Experiment` の docstring は「同じspecなら常にビット同一」と書いているが、サーバー設定をまたぐと成り立たない。 | `tests/test_probsim.py`, docstring |
| 7 | `work_per_trial` が「チャンク分割」「受付上限（max_work）」の二役を兼ねている。P3-02 で時間モデルに合わせて変更する予定のため、このままだと **乱数レイアウトが無関係な変更で壊れる**。 | `Generator.work_per_trial` |

**実測（再現）**: 同一 spec・seed=11 で `chunk_elements` を変えると平均が 0.001876 と 0.000176（chunk_size 5000 と 200）。
同一の y 配列（20万個）を 4 通りのチャンクで併合すると、平均・分散が 4 通りの異なるビットパターンになった。

## 3. 設計

### 3-1. 論理ブロック（RNGの単位）と処理チャンク（スケジューリングの単位）を分離する

- **論理ブロック** `b`: 連続する `B` 試行。ブロックごとに独立なRNGを持つ。
  `rng(b) = Generator(PCG64(SeedSequence(entropy=seed, spawn_key=(b,))))`
- 試行 `i` は `b = i // B`、ブロック内の行 `r = i % B` に **常に** 対応する。サーバー設定・並列度に依存しない。
- **処理チャンク**: 隣り合う整数個のブロックをまとめた、スケジューリング／進捗／並列の単位。結果には影響しない。
  `blocks_per_chunk = max(1, chunk_elements // BLOCK_ELEMENTS)`。`chunk_elements` は事実上「並列タスクの粒度」の調整値になる。
- ブロックの大きさ:
  `B = block_trials(n) = max(1, BLOCK_ELEMENTS // generator.elements_per_trial(n))`、`BLOCK_ELEMENTS = 2,000,000`。

#### 重要：固定するのは「試行数」ではなく「要素数の予算」

依頼文の「固定サイズ」を **サーバー設定から独立で、仕様（n・生成器）だけで決まる値** と解釈しました（要確認：決定D1）。
**試行数を固定する案（例 B=1000）は採用できません。** 理由:

- ブロック全体を一度にメモリに載せる必要があり、必要量は `B × n × 8バイト`。`max_path_length=1,000,000` では B=1000 で約 8 GB。B=64 でも 512 MB。
- Markov は時間方向の Python ループで、1ステップあたりの固定コストが支配的。Bが小さいと極端に遅くなる（実測は §4）。

要素予算方式では `B` は `n` だけで決まるので、「サーバーの chunk_size から独立」という目的は満たします。

### 3-2. ブロックサイズ `BLOCK_ELEMENTS = 2,000,000` の根拠

試作（使い捨て・リポジトリ未変更、`prototype/`）で、iid／Markov／非復元抽出について測定しました（サンドボックス、参考値）。

| 観点 | 結果 | 結論 |
|---|---|---|
| RNG生成コスト | 1ブロックあたり 9.4 µs | ブロックが多くても無視できる（1,832ブロックでも約17 ms） |
| iid正規 n=30、100万試行 | E=2^14〜2e6 で時間はほぼ同じ（0.41〜0.42秒）。E=8.4M でやや悪化 | iidは大きさに鈍感 |
| **Markov n=1000、4,000試行** | E=65,536 で **4.56倍遅い**、E=262,144 で **1.89倍**、E=2,000,000 で 0.84倍、E=8.4M で 0.94倍 | **小さいEは不可**。2e6付近が下限 |
| trace（1試行の再生成） | Markov n=1000: E=2e6 で 40 ms、E=8.4M で 157 ms | 大きすぎると重くなる |
| 1ブロックのメモリ | 2e6要素 ≒ 16 MB（float64）。ピーク測定は旧実装以下 | 現行の既定と同等 |
| 互換性（§3-6） | E=2,000,000 は現行の既定 `chunk_elements` と同値 | 既定設定の結果を多くの場合そのまま保てる |

→ **2,000,000 を採用**（Markovの下限・trace上限・メモリ・互換性の4条件を同時に満たす値）。

### 3-3. Generator 契約への追加（既存の責務は維持）

1. `elements_per_trial(n) -> int`（新規・任意）: **乱数レイアウトの凍結用**。既定は `work_per_trial(n)` に委譲（第三者プラグインの動作を変えない）。
   組込みは現在値を固定して返す（iid: `n`、非復元: `N+n`、Markov: `n*k`）。以後 `work_per_trial`（受付上限・時間モデル）は自由に変更できる（P3-02）。
   `elements_per_trial` を変えるとレイアウトが変わるため、レイアウトIDまたは生成器 `version` の更新が必要。
2. `rng_prefix_stable: bool = False`（新規・クラス属性）: 「`sample(n, k, rng)` が `sample(n, B, rng)` の先頭k行と一致する」ことの宣言。
   調査結果（§4）: **iid 全7分布と非復元抽出3方式は成立、Markov は不成立**（ステップ→試行の順で乱数を引くため）。
   - 成立する生成器: 部分ブロック（最後のブロック・小さい実験・trace）で必要な行だけを生成する。
   - 成立しない生成器（既定）: ブロック全体を生成して必要な行だけ切り出す。最大で1ブロック分の余分な計算。
   - 宣言はプロパティテストで保護する（NumPyの実装依存）。実測では、全ブロック生成を強制すると小さな実験（n=30、1万試行）が **4.6倍遅い**（26 ms 対 5.6 ms）ため、この区別は必要。

### 3-4. 要約値の計算

`summarize` を **最終的な y 配列（試行順）から直接** 計算する（`np.mean`・二段階の分散）。
チャンク・ブロックの併合順に依存しなくなる。`RunningMoments` は部品として残す（将来のストリーミング用）が `run()` では使わない。
`summarize(y, moments=None)` として後方互換を保つ。数値は従来と最終桁がわずかに異なりうる（決定D6）。

### 3-5. バージョン管理

- `RNG_LAYOUT = "pcg64-block-v2"`: **ビット生成器（PCG64）＋ シード構成（`SeedSequence(seed, spawn_key=(block,))`）＋ BLOCK_ELEMENTS ＋ 部分ブロック規則** を一括で識別する文字列。
  これらのどれかを変えたら必ず新しいIDにする。現行の暗黙の方式は `pcg64-chunk-v1`（呼び名のみ。再現モードは提供しない、決定D3）。
- **レスポンス**: `spec.rng_layout`（echo）と `meta.rng_layout`、`meta.block_trials`、`meta.block_elements`。`meta.chunk_size` は互換のため残す（意味は「処理チャンクの試行数」）。
- **リクエスト**: 任意の `rng_layout`。省略時は現行レイアウト。未対応の値は 422 `ParameterError`（`loc: ["rng_layout"]`）。trace も同様。
- **キャッシュキー**: `canonical` に `rng_layout` を追加。`chunk_elements` は結果に影響しないので **入れない**。
  共有ストア（P4-03）では NumPy の版も入れる。meta の `numpy_version` は P0-09 と合わせて追加。
- 生成器・統計量の `version` は従来どおり meta に入る（プラグインの出力が変わる変更は version を上げる）。

### 3-6. 既存実験との互換性（調査＋試作の結果）

`spawn_key=(block,)` を維持すると、**既定設定のサーバーで過去に得られた結果の多くがそのまま再現される**（決定D2）。
試作で旧実装（既定設定）と新レイアウトを比較しました。

| ケース | 旧実装と同一か |
|---|---|
| iid正規 n=30、10試行／20万試行（最後が部分ブロック） | 同一 |
| iid Poisson n=10、30万試行 | 同一 |
| 非復元 N=500・n=40、2万試行 | 同一 |
| Markov n=50、10万試行（完全ブロックのみ） | 同一 |
| Markov n=50、7万試行（最後が部分ブロック） | **異なる**（旧は必要行だけを生成） |
| Markov n=50、1,000試行（単一の部分ブロック） | **異なる** |

旧実装は `chunk_elements` に依存していたため、もともと再現性は保証されていませんでした。
サーバー側に結果の永続保存はなく（キャッシュはプロセス内のLRUのみ）、影響範囲は「利用者が保存した (spec, seed)」に限られます。
P2-02 では、**ベースラインタグのコードで生成したゴールデン値**（iid・非復元の既定設定）との一致をテストに入れて、この互換性を固定します。

### 3-7. trace との整合性

`trial(i)` は `b=i//B, r=i%B` からブロックを特定し、prefix-stable なら行 `0..r` だけ、そうでなければブロック全体を生成して、
行 `r` に統計量を適用する。行ごとの統計量がビット不変であることを確認済み（§4）なので、`run` の `y[i]` と一致する。
再生成コストは最大で1ブロック分（Markov n=1000 で約40 ms）。サーバー設定に依存しないので、run と trace の間で設定が変わっても一致する。

### 3-8. 並列実行・範囲再実行・延長への対応

- ブロックは互いに独立で、ブロック番号だけで一意に決まるタスクになる。`Experiment` は 596 バイトで pickle でき、
  試作で 1／2／4 プロセス（fork）の結果が一致（Markov を含む）。
- 任意の試行範囲 `[lo, hi)` は、該当ブロックを生成して切り出せば、全体実行の同じ範囲とビット一致（試作で確認）。
- **延長**: 試行数を増やしても先頭部分は変わらない（30万試行の結果＝50万試行の先頭30万、試作で確認）。
- 実行順を逆にしても結果は同一（試作で確認）。

### 3-9. 保証の範囲（明文化する内容）

**保証する**: 次が全て同じなら、`y`・要約値・ヒストグラム・収束曲線・examples・trace の結果がビット同一。
(spec: generator/statistic とそのパラメータ・n・trials)、seed、`rng_layout`、generator／statistic の `version`、**同じNumPyの版**。
chunk_elements、プロセス数、実行順、範囲の分割方法は結果に影響しない。

**保証しない**: NumPy の版が変わった場合（分布変換の実装が変わりうる）、異なるCPU・OS間のビット一致。
→ meta に `numpy_version` を記録して差異を追跡可能にする（P0-09）。ゴールデン値テスト（P2-03）で版更新時の変化を検知する。

**統計量の契約（新規に明文化）**: `Statistic.compute` は各行について、**他の行・バッチの大きさに依存しないビット同一の値** を返すこと。
組込み12統計量（`running` を含む）を、実数・整数・重い裾の3種のパスと7通りの分割で検査し、252通りでビット差0件（§4）。
プラグイン契約ハーネス（P2-13）で第三者プラグインも検査できるようにする。

## 4. 試作による検証の要約（`prototype/`、使い捨て）

| 検証 | 結果 |
|---|---|
| 先頭k行の一致（B=100、k=1/7/50/99、3シード） | iid 7分布・非復元3方式は成立。**Markov（2種）は不成立** |
| 統計量の行方向ビット不変（12統計量×3パス種×7分割、running含む） | 252通り、差0件 |
| 併合順による要約値のばらつき | 同一yで4分割→4通りの異なるビットパターン |
| 新レイアウトと旧実装（既定設定）の一致 | §3-6 の表のとおり |
| ブロック逆順実行・任意範囲・試行数延長・並列(1/2/4)・Markov並列 | すべて一致 |
| 性能・メモリ・trace | §3-2 の表のとおり（試作は要約・ヒストグラム等を含まない。**傾向を見る値**で、P2-02 で実装後に前後比較する） |

## 5. 変更するファイル（P2-02の見込み）

| ファイル | 変更内容 |
|---|---|
| `core/generator.py` | `elements_per_trial`、`rng_prefix_stable` を追加。`work_per_trial` の説明を受付上限用に整理 |
| `core/experiment.py` | ブロック分割・`RNG_LAYOUT`・`BLOCK_ELEMENTS`、`_block_rng`、`run`／`trial` の再構成、チャンク＝ブロックのまとまり、（決定D5次第で）`workers` |
| `core/analysis.py` | `summarize(y, moments=None)`：yから直接計算 |
| `core/results.py` | `ExperimentResult` に `rng_layout`・`block_trials`、`chunk_size` の意味の整理 |
| `builtin/generators/{iid,without_replacement,markov}.py` | `elements_per_trial` の固定値、`rng_prefix_stable` |
| `service/experiment_service.py` | リクエストの `rng_layout`、`canonical`、spec・meta の追加、trace、未対応レイアウトのエラー |
| `tests/test_probsim.py`（＋新規 `tests/test_reproducibility.py`） | 下記のテスト計画 |
| `README.md`／`backend/README.md`／新規 `docs/reproducibility.md` | 保証の範囲と契約の明文化 |
| フロントエンド | 変更不要（`meta` の `chunk_size` などは未使用） |
| `examples/probsim_extras` | 変更不要（既定値で安全側。`rng_prefix_stable` は偽） |

## 6. テスト計画（P2-02）

依頼の必須7項目に加え、設計の前提を保護するテストを追加します。

| # | テスト | 期待結果 |
|---|---|---|
| 1 | 同一spec・seedの再実行 | y・要約・ヒストグラム・収束・examples がビット一致 |
| 2 | `chunk_elements` を多数変更（1、小、既定、巨大、非整数倍） | 全生成器族でビット一致（要約値を含む） |
| 3 | 論理ブロック境界をまたぐ（trials = kB−1, kB, kB+1 など、nの大小） | 一致 |
| 4 | 範囲分割実行（ブロック単位・任意の試行範囲） | 一括実行の対応範囲とビット一致 |
| 5 | 個別 trial の再生成（境界付近、全組込み生成器） | `y[i]` と path が厳密一致（`assertAlmostEqual` ではなく等価比較） |
| 6 | 並列度 1／2／4（プロセスプール） | ビット一致 |
| 7 | RNGレイアウトの識別 | echo される／未対応値は422／`canonical` がレイアウトで変わる／BLOCK_ELEMENTS を変えると結果が変わることを負の対照で確認 |
| 8 | `rng_prefix_stable` のプロパティテスト | 宣言した生成器で成立、Markov は偽であること |
| 9 | 統計量の行方向ビット不変（組込み全統計量、running含む） | 差0件 |
| 10 | 延長性（試行数を増やしても先頭は不変） | 一致 |
| 11 | 旧実装との互換ゴールデン値（ベースラインタグのコードで生成） | iid・非復元（既定設定）で一致 |
| 12 | 性能・メモリの前後比較（ベンチ） | 受け入れ基準: 主要ケースで時間・ピークメモリが旧実装の +10% 以内、小さな実験は同等以下 |

既存テストの修正: `test_same_spec_same_result_and_trial_reproduction`（非公開 `_chunks()` に依存、`places=12`）と
`test_chunking_does_not_change_distribution`（分布のみ検証）を、ビット一致の検証に置き換える。

## 7. リスクと未決定事項

**実装前に確認が必要な決定**

| ID | 内容 | 推奨 |
|---|---|---|
| D1 | 「固定サイズ」の解釈。要素数の予算を固定（ブロックの試行数は n から決定）／試行数を固定 | 要素予算（試行数固定はメモリとMarkov性能で不可、§3-1） |
| D2 | 旧実装の既定設定の結果を可能な範囲で保つ（`spawn_key=(block,)` を維持）／レイアウトIDをシードに混ぜて完全に分離 | 維持（§3-6） |
| D3 | 旧レイアウト（chunk-v1）の再現モードを提供するか | 提供しない（旧結果はもともと保証外） |
| D4 | Generator 契約への任意メソッド・属性の追加（`elements_per_trial`、`rng_prefix_stable`。既定は安全側） | 追加 |
| D5 | P2-02 に最小の並列実行（`workers`、プロセスプール）を含めるか。必須テスト「並列度」に必要。含めない場合は「ブロックの任意順実行」で代替し、並列度テストをP3-05に回す | 含める（サービス統合・上限・キャンセルは P3-05） |
| D6 | 要約値を y から直接計算（従来と最終桁がわずかに異なりうる） | 採用 |

**リスク**

- `rng_prefix_stable` の成立（特に非復元の `permuted`）はNumPyの実装依存。プロパティテストで保護し、保証範囲を「同じNumPy版」に限定する。
- 非 prefix-stable の生成器は、最後の部分ブロックで最大1ブロック分の余分な生成が起きる（Markov で n が大きいとB=1なので影響なし）。
- `elements_per_trial` を変更する将来の変更はレイアウトを壊す。変更時にレイアウトIDまたは生成器 version を更新するルールを契約に明記する。
- 試作の性能値は要約等を含まない参考値。実装後に前後比較を行う（受け入れ基準はテスト12）。

## 8. 実装メモ（P2-02、2026-12-12）

承認された D1〜D6 のとおりに実装しました。設計から具体化・変更した点は次のとおりです。

- **処理チャンクの粒度**: `blocks_per_chunk = max(1, chunk_elements // block_elements)`（`block_elements` は実際のブロックの要素数）。`chunk_elements` は並列タスクの粒度の調整値になり、結果に影響しない。
- **追加した公開要素**: `Experiment.run_range(start, stop)`（任意の試行範囲）、`Experiment(workers=, rng_layout=)`、`core.rng_layout`（`RNG_LAYOUT`、`BLOCK_ELEMENTS`、`block_rng`、`check_prefix_stability`）、`Generator.rng_prefix_stable`・`elements_per_trial`、`Limits.workers`（サーバー内部の設定。`/catalog` の `limits` には出さない）。
- **並列実行**: `workers > 1` は `spawn` のプロセスプール（スレッドを持つサーバーでも安全で、OSに依存しない）を毎回作る最小実装。共有プール・キャンセル・上限は P3-05。
- **性能（同一環境の前後比較）**: iid・非復元・中央値は旧実装と同等（0.97〜1.01倍）。**Markov の小さな実験（n=30・1万試行など）は約3倍遅い**（約12 ms → 36 ms）。非 prefix-stable の生成器は、最後の部分ブロックでもブロック全体を生成するため（3-3 節で予告したコスト）。ピークメモリは最大でも約16 MB（1ブロック分）。改善案（全ブロックの乱数を引きつつ必要な行だけを計算する）は P3-04 の候補。
- **未実施**: NumPy の版違い・OS 違いでの結果の検証（保証範囲外）、`P0-09`（meta への `numpy_version`）。
