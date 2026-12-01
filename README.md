# Vortex Nexus

Демо ядра **Vortex Autopoietic Core** — компактный ternary/SWAR runtime на Rust (Apple M3), который умеет сам искать более быстрые hot-path ядра, компилировать их в `.dylib` и подменять в живом процессе без `unsafe` в верхних слоях.

> Для коллеги: высокоуровневый обзор «идея → результаты → как тестировать» — [`docs/DEMO_OVERVIEW_RU.md`](docs/DEMO_OVERVIEW_RU.md).

## Идея

Обычная нейросеть «зашита» в статический код. Здесь наоборот:

1. Есть **кристалл состояния** (эпохи, lineage, snapshot `.vortex`).
2. Есть **hot-path таблица** (`HotPathDispatchTable`) — слоты вроде quantize / tdot / chiral.
3. Миссия `/mission` запускает **дарвиновский турнир**: генерит мутации ядер → меряет скорость и паритет → победителя ставит чемпионом.
4. Чемпион может быть не только SWAR-вариантом в бинарнике, а **свежим `.dylib`**, скомпилированным `rustc` на лету.

Цель демо: показать замкнутый цикл **измерить → мутировать → проверить → встроить → пережить рестарт**.

## Что внутри

| Крейт | Роль |
| --- | --- |
| `vortex-core` | trit-плоскости, tdot, chiral, arena, hotpath, snapshot |
| `vortex-gate` | TenStageGate, mentor/`rustc`, mutator, AsmInspector, red-team |
| `vortex-daemon` | резонансный движок, миссии, REPL, персистентность |
| `vortex-foundry` / `surgeon` / … | кристаллизация, hub/hive, вспомогательные органы |

Стек заточен под **8 GB RAM / M3**: тонкий release-профиль, debug без тяжёлых dSYM.

## Что тестировали

Интеграционные milestone-тесты в `crates/vortex-daemon/tests/`:

| Milestone | Суть проверки |
| --- | --- |
| M16 | автономная миссия end-to-end |
| M17 | турнир + live hot-swap чемпионов в `HotPathDispatchTable` |
| M18 | `RustKernelMutator` → `cdylib`, Gen1/Gen2, lock-free dylib + warm-up/median |
| M19 | `AsmInspector` (otool), ABI `&PlaneBlock8`, self-heal `.dylib` из snapshot, chiral red-team |

Ключевые инварианты:

- паритет с baseline ≈ `0` (не ускоряемся ценой поломки математики);
- в release нет «нулевых наносекунд» на бенчах;
- после удаления `.dylib` с диска snapshot **сам пересобирает** чемпиона из подписанного исходника;
- перед промоушеном dylib проходит **6 экстремальных** bitplane-профилей (AllZeros / AllOnes / Checkerboard / Spike / Trap / Sparse).

Запуск:

```bash
cargo test -p vortex-daemon --test milestone19_asm_persistence_and_redteam
cargo test -p vortex-daemon --test milestone19_asm_persistence_and_redteam --release
```

## Что получили (M19, Apple M3)

Реальные цифры с прогона `--release` на этой машине:

**Asm / ABI.** Передача `&PlaneBlock8` вместо by-value (128 байт × 2) убирает лишний stack spill:

- `vortex_hot_tdot` DualAccumulatorILP → `insns=232`, `simd/cnt=20`, `branches=18`, **`spills=0`**

**Турнир → dylib-чемпионы:**

| Слот | Чемпион | vs Epoch0 |
| --- | --- | --- |
| QuantizeRowFn | DualAccumulatorILP | ~**3.7×** |
| TdotSliceFn | LoopUnroll4 | ~**5.2×** |
| ChiralDissonanceFn | LoopUnroll4 | ~**3.8×** |

**Self-heal.** Snapshot `genesis.vortex` → удалили `.dylib` → `load_crystal_snapshot` → пересборка из `champion_source_rs`, слоты остались `DylibChampion`, hot-forward не откатился к Epoch 0.

**Red-team.** Промоушен только после 6/6 экстремальных профилей с нулевой ошибкой паритета.

## Куда развивать дальше

1. **Стабильный tdot в debug** — сейчас в debug слот иногда не бьёт baseline по latency; нужна калибровка бенча/мутаций.
2. **Больше слотов и доноров** — topology, attention-ядра, реальные HF-веса (сейчас крупные `.safetensors` в git не лежат).
3. **Безопасный супер-оптимизатор** — поиск по SIMD-интринсикам под контролем AsmInspector (лимит spills/branches).
4. **Распределённый кристалл** — шаринг sealed champions между нодами без деградации ABI.
5. **Публичный demo-path** — один CLI-командой: bootstrap → mission → status → snapshot.

## Быстрый старт

```bash
git clone <этот-репо>
cd vortex-nexus
cargo test -p vortex-gate --lib
cargo test -p vortex-daemon --test milestone17_true_rsi_hotswap --release
```

Нужны: Rust toolchain, на macOS — `otool` (для AsmInspector).

## Статус

Исследовательское демо / R&D-срез. Не production SDK. Лицензия workspace: MIT OR Apache-2.0.
