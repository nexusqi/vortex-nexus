# Vortex Nexus — обзор для коллеги

Коротко: что это за демо, что уже работает, и как самому прогнать проверку.

---

## 1. Общая идея

Мы проверяли гипотезу:

> Можно ли сделать runtime, который **сам** находит более быстрые ядра hot-path, компилирует их в нативный `.dylib`, подменяет в живом процессе и **не ломает** математику — а после рестарта/потери файлов ещё и сам восстанавливается.

Обычный ML-стек: веса + фиксированный C++/CUDA kernel.  
Здесь поверх ternary/SWAR-ядра крутится **замкнутый цикл самоулучшения**:

```
измерить baseline
    → сгенерировать мутации Rust-ядер
    → сверить паритет (ошибка ≈ 0)
    → выбрать победителя по latency
    → скомпилировать cdylib
    → hot-swap в HotPathDispatchTable
    → сохранить в .vortex snapshot
    → при потере .dylib — пересобрать из sealed source
```

Это не «ещё один фреймворк», а R&D-демо **автопоэтического** ядра: кристалл состояния + эволюционный турнир + живой dispatch.

---

## 2. Что удалось сделать

### Уже работает end-to-end

| Возможность | Статус |
| --- | --- |
| Автономная миссия (`/mission`) с турниром кандидатов | ✅ |
| Live hot-swap чемпионов без рестарта процесса | ✅ |
| Генерация мутаций (`RustKernelMutator`) → `rustc --crate-type cdylib` | ✅ |
| Zero-copy ABI: крупные блоки по `&PlaneBlock8` (меньше spill на ARM64) | ✅ |
| Asm-интроспекция через `otool`/`objdump` (`AsmInspector`) | ✅ |
| Snapshot `.vortex` с исходником чемпиона + BLAKE3 | ✅ |
| Self-heal: удалили `.dylib` → при загрузке snapshot пересобрался сам | ✅ |
| Chiral red-team: 6 экстремальных bitplane-профилей перед промоушеном | ✅ |

### Цифры с Apple M3 (`--release`, M19)

Ускорение слотов относительно Epoch-0 baseline:

| Слот | Типичный чемпион | Ускорение |
| --- | --- | --- |
| QuantizeRowFn | DualAccumulatorILP | ~3.7× |
| TdotSliceFn | LoopUnroll4 | ~5.2× |
| ChiralDissonanceFn | LoopUnroll4 | ~3.8× |

Для tdot с ref-ABI AsmInspector показывал порядка:

`insns≈232`, `simd/cnt≈20`, `branches≈18`, **`spills=0`**.

Важно: ускорение допускается **только** при паритете с oracle/baseline (ошибка ≈ 0). Иначе слот удерживается (`[SLOT RETAINED]`).

### Чего это ещё не делает

- Не production SDK и не готовый inference-сервер.
- Крупные donor-веса (`.safetensors`) в git не лежат.
- В debug отдельные слоты (например tdot) иногда не бьют baseline по latency — смотреть лучше `--release`.

---

## 3. Как тестировать (чеклист коллеге)

### Требования

- macOS (проверялось на Apple Silicon / M3)
- Rust toolchain (`rustc` + `cargo`)
- `otool` (идёт с Xcode CLT) — нужен для AsmInspector в M19

```bash
rustc --version
cargo --version
xcode-select -p   # или: which otool
```

### Клон и сборка

```bash
git clone git@github.com:nexusqi/vortex-nexus.git
# или: https://github.com/nexusqi/vortex-nexus.git
cd vortex-nexus
cargo build -p vortex-daemon
```

Репозиторий **private** — нужен доступ к org `nexusqi`.

### Минимальный smoke (быстро)

```bash
cargo test -p vortex-gate --lib
```

Ожидание: unit-тесты mutator / AsmInspector / red-team — зелёные.

### Главные интеграционные прогоны

Рекомендуется **`--release`** (стабильнее по latency и ближе к реальным цифрам):

```bash
# M17 — турнир + live hot-swap
cargo test -p vortex-daemon --test milestone17_true_rsi_hotswap --release -- --nocapture

# M18 — mutator → cdylib, Gen1/Gen2
cargo test -p vortex-daemon --test milestone18_open_ended_superoptimizer --release -- --nocapture

# M19 — asm telemetry + snapshot self-heal + red-team
cargo test -p vortex-daemon --test milestone19_asm_persistence_and_redteam --release -- --nocapture
```

`--nocapture` полезен: в лог печатаются `[ASM]`, `[REDTEAM]`, статусы чемпионов и ns/op.

### Что считать успехом

1. Тесты **exit 0**.
2. В логе M17/M18 есть `NEW CHAMPION` (или честный `[SLOT RETAINED]` без падения миссии).
3. В M19:
   - есть строка AsmTelemetry (`insns=… spills=…`);
   - после удаления `.dylib` и reload snapshot слоты снова `DylibChampion`;
   - файлы `.dylib` появляются заново (self-heal).
4. В status-репорте видны `Active Hot-Path Champions` и метрики `asm[...]`.

### Если что-то красное

| Симптом | Что проверить |
| --- | --- |
| `rustc` / cdylib fail | `rustc` в PATH, место на диске под `target/` |
| AsmInspector пустой / 0 instructions | установлен ли `otool` |
| Медленно / OOM | гонять с `--release`, не параллелить тяжёлые тесты зря |
| Нет доступа к репо | права в GitHub org `nexusqi` |

Полный набор milestone-тестов лежит в `crates/vortex-daemon/tests/`.

---

## 4. Карта кода (куда смотреть)

| Куда | Зачем |
| --- | --- |
| `crates/vortex-core/src/hotpath.rs` | dispatch-таблица, dylib ABI, warm-up |
| `crates/vortex-gate/src/mutator.rs` | генерация ядер + compile cdylib |
| `crates/vortex-gate/src/asm_inspector.rs` | разбор ARM64 / spills |
| `crates/vortex-gate/src/redteam.rs` | 6 adversarial профилей |
| `crates/vortex-daemon/src/resonance.rs` | миссии, турнир, snapshot restore/heal |
| `crates/vortex-daemon/tests/milestone19_*.rs` | эталонный e2e сценарий |

---

## 5. Одним абзацем

**Vortex Nexus** — демо runtime’а, который сам эволюционирует hot-path ядра: мутирует Rust-код, проверяет паритет, компилирует `.dylib`, подменяет в процессе и восстанавливает чемпионов из snapshot. На M3 в release получены ускорения порядка 3–5× на ключевых слотах при нулевой ошибке паритета и рабочим self-heal. Чтобы убедиться — прогони `milestone17` / `18` / `19` с `--release -- --nocapture`.
