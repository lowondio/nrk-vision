# Архітектура NRK Thermal Vision: рівні та модулі

Автономний двоканальний пайплайн детекції й супроводу людей для НРК: основний канал — тепловізор **Patrul MINI3** (`640×512`), допоміжний — **4K RGB Waveshare IMX678**. Етапи працюють ізольовано й з’єднані чергами **`drop-oldest`** (1–2 кадри), щоб не накопичувати затримку. Повна специфікація — у [prd.md](prd.md).

---

## Поділ на рівні та поточний статус

- **Core та Pipeline** (`core/`, `pipeline/`) — **Готово**
  Контракти даних, YAML+Pydantic конфіги з відкатом, черги без лагу, оркестратор (`deterministic` / `realtime`) та вікно відладки `DebugHUD`.
- **Рівень 0. SelfCheck** *(заплановано)* — **TODO**
  Стартова перевірка камер, SSD, АКБ, RTC, прогрів у мороз і вибір безпечного стартового режиму (`Monitoring` / `Degraded` / «Лише запис»).
- **Рівень 1. Захоплення сенсорів** (`stage1_capture/`) — **Частково готово**
  Готові емулятор відео (`ReplayFrameSource`), байпас `NUC_FREEZE` та астрономічний контролер «День / Сутінки / Ніч» за RTC (без GPS через РЕБ). Залишилися реальні USB-драйвери камер, `Frame Health Guard` і автовідновлення USB.
- **Рівень 2. Препроцесинг, погода та енергоощадження** (`stage2_preprocess/`) — **Готово**
  Буфер оригіналів, геометрія thermal ↔ 4K RGB, тайлінг 4K, захист від засвіту вогнем і тряски, 6 погодних режимів (вибірково/авто), шлюз MOG2 з `forced_wakeup` та `active_track_hold`.
- **Рівень 3. Детекція** (`stage3_detection/`) — **Частково готово**
  Готові фасад і обгортки thermal YOLO (`640×512`) та 3-режимного 4K RGB YOLO (ROI, «Спека», періодичний скан + burst), злиття тайлів NMS/WBF і CPU-заглушка. Залишилися бойові ваги TensorRT.
- **Рівень 4. Трекінг, верифікація та фільтрація** (`stage4_tracking/`) — **Готово**
  `BoT-SORT` без Re-ID (тримає нерухомих людей і паузи NUC), окремий трекер флангів + зворотна проєкція центру, безпечний фільтр мікрошуму/опадів, мультисенсорний score, азимут/дальність/групи та feedback у Рівні 2–3.
- **Рівень 5. Рішення, запис і зв’язок** (`stage5_decisions/`) — **Частково готово**
  Готові рівні L0–L3, антиспам/cooldown (з переносом Фланг↔Центр), запис кліпів на SSD, SQLite Store-and-Forward і ескалація. Залишився реальний радіотранспорт замість `ConsoleNotifier` і прийом відповідей оператора.
- **Рівень 6. Автономність і живучість** *(заплановано)* — **TODO**
  Тепловий бюджет Jetson і плавна деградація, контроль АКБ + safe shutdown, `Heartbeat`, квоти SSD (захист L2/L3), `systemd` + Watchdog.

---

## Модулі коду (`src/nrk_vision/`)

### `core/` — спільна основа
- [`contracts.py`](../src/nrk_vision/core/contracts.py) — незмінні структури даних між етапами (`FramePacket`, `PreprocessOutput`, `DetectionBatch`, `TrackEvent`, `AlertPacket`, `TrackFeedback`).
- [`enums.py`](../src/nrk_vision/core/enums.py) — спільні статуси й режими (сенсори, погода, день/ніч, зони Центр/Фланг, стани треку, L0–L3).
- [`config.py`](../src/nrk_vision/core/config.py) — YAML+Pydantic схема (`AppConfig`), завантаження профілів і відкат до останньої робочої версії (`load_config_with_rollback`).
- [`queues.py`](../src/nrk_vision/core/queues.py) — потокобезпечна черга `DropOldestQueue` (ємність 1–2 кадри, при переповненні викидає найстаріший).

### `pipeline/` — збірка та візуалізація
- [`orchestrator.py`](../src/nrk_vision/pipeline/orchestrator.py) — `PipelineOrchestrator`: з’єднує Рівні 1–5 (покроково або багатопотоково), керує байпасом `NUC_FREEZE`, feedback Stage 4 → Stage 2/3 та метриками.
- [`debug_hud.py`](../src/nrk_vision/pipeline/debug_hud.py) — 4-панельне вікно відладки (`DebugHUD`): thermal, 4K RGB/ROI, маска MOG2, статуси шлюзу (`OPEN`, `TRACK_HOLD`, `WAKEUP` тощо) і запис відео.

### `stage1_capture/` — Рівень 1 (захоплення)
- [`base.py`](../src/nrk_vision/stage1_capture/base.py) — абстрактний інтерфейс джерела кадрів (`BaseFrameSource`).
- [`replay_source.py`](../src/nrk_vision/stage1_capture/replay_source.py) — `ReplayFrameSource`: читання з папок зображень або відео + симуляція пауз `NUC_FREEZE`.
- [`daylight.py`](../src/nrk_vision/stage1_capture/daylight.py) — `DaylightController`: астрономічний «День / Сутінки / Ніч» за RTC (UTC) і фіксованими координатами (без GPS через РЕБ), сон RGB вночі.

### `stage2_preprocess/` — Рівень 2 (підготовка й енергоощадження)
- [`processor.py`](../src/nrk_vision/stage2_preprocess/processor.py) — фасад `Stage2Preprocessor`: виконує кроки препроцесингу й пакує тензор `640×512`.
- [`params.py`](../src/nrk_vision/stage2_preprocess/params.py) — `Stage2Params`: додаткові параметри рівня, прив’язані до `PreprocessConfig`.
- [`geometry.py`](../src/nrk_vision/stage2_preprocess/geometry.py) — `GeometryProjector`: калібрування, переведення координат thermal ↔ 4K RGB, ROI-кропи, мапа зон Центр/Фланг.
- [`rgb_tiler.py`](../src/nrk_vision/stage2_preprocess/rgb_tiler.py) — `ModularRgbTiler`: нарізка 4K RGB на тайли (`2_tiles_640` / сітка) та нативні квадратні вікна.
- [`agc_stabilizer.py`](../src/nrk_vision/stage2_preprocess/agc_stabilizer.py) — `AGCStabilizer`: приглушення засвіту вогнем (AGC-кламп), стабілізація тряски, режим `record_only`.
- [`weather.py`](../src/nrk_vision/stage2_preprocess/weather.py) — `WeatherClassifier`: 6 погодних режимів із 3 рівнями керування (ручний / вибірковий / авто з гістерезисом; базово увімкнений лише `HIGH_WIND`).
- [`motion_gate.py`](../src/nrk_vision/stage2_preprocess/motion_gate.py) — `MotionGate` (MOG2): маска корпусу НРК, пропуск порожніх сцен, `forced_wakeup`, постійно відкритий шлюз при активних треках (`active_track_hold`) та `bg_anomaly_map` (для Рівня 3).
- [`ring_buffer.py`](../src/nrk_vision/stage2_preprocess/ring_buffer.py) — `OriginalRingBuffer`: кільцевий буфер останніх оригінальних кадрів для запису кліпів.

### `stage3_detection/` — Рівень 3 (детекція)
- [`base.py`](../src/nrk_vision/stage3_detection/base.py) — інтерфейс `BaseDetector` і протоколи взаємодії з Рівнем 2.
- [`detector_service.py`](../src/nrk_vision/stage3_detection/detector_service.py) — фасад `Stage3Detector`: thermal YOLO + 3 режими 4K RGB (точковий ROI, скан у «Спеку», періодичний скан 10 с + burst).
- [`yolo_thermal.py`](../src/nrk_vision/stage3_detection/yolo_thermal.py) — `ThermalYoloDetector`: інференс `640×512` без letterbox (`.pt` / `.onnx` / `.engine`).
- [`yolo_rgb.py`](../src/nrk_vision/stage3_detection/yolo_rgb.py) — `RgbRoiDetector`: інференс 4K RGB для тайлів і пакетів ROI-кропів.
- [`tile_fusion.py`](../src/nrk_vision/stage3_detection/tile_fusion.py) — склеювання дублікатів на стиках тайлів (NMS / WBF) та підготовка burst-вікон.
- [`mock_detector.py`](../src/nrk_vision/stage3_detection/mock_detector.py) — `MockDetector`: CPU-заглушка для тестів і прогонів без ML-ваг.

### `stage4_tracking/` — Рівень 4 (трекінг і верифікація)
- [`service.py`](../src/nrk_vision/stage4_tracking/service.py) — фасад `Stage4TrackerService`: розділення Центр/Фланг, проєкція RGB→thermal, керування двома трекерами та формування `TrackFeedback`.
- [`tracker.py`](../src/nrk_vision/stage4_tracking/tracker.py) — `BoTSortTracker` без Re-ID: веде ID між кадрами, утримує нерухомих людей і паузи `NUC_FREEZE` у стані `Lost`.
- [`fp_filters.py`](../src/nrk_vision/stage4_tracking/fp_filters.py) — `FalsePositiveFilter`: адаптивне вікно підтвердження `N` і фільтр дрібних опадів/мікрошуму (без ризикованих евристик форми/фону).
- [`fusion.py`](../src/nrk_vision/stage4_tracking/fusion.py) — `SensorFusionScorer`: об’єднаний score `thermal + RGB` з урахуванням погоди, сну RGB і штрафу флангів.
- [`spatial.py`](../src/nrk_vision/stage4_tracking/spatial.py) — `SpatialAnalyzer`: азимут (окремо для FOV thermal і RGB), сектор дальності (`CLOSE` / `MEDIUM` / `FAR`) і розмір групи.

### `stage5_decisions/` — Рівень 5 (рішення, запис і зв’язок)
- [`engine.py`](../src/nrk_vision/stage5_decisions/engine.py) — `Stage5DecisionEngine`: рівні тривог L0–L3, антиспам/cooldown (із переносом Фланг↔Центр) та ескалація.
- [`clip_writer.py`](../src/nrk_vision/stage5_decisions/clip_writer.py) — `EventClipWriter`: локальний запис відеокліпів, кропів, метаданих і журналу відгуків оператора.
- [`outbox.py`](../src/nrk_vision/stage5_decisions/outbox.py) — `StoreAndForwardOutbox` (SQLite): гарантована черга відправки з пріоритетом L3 > L2 (спершу легкий пакет, потім відеокліп).
- [`notifier.py`](../src/nrk_vision/stage5_decisions/notifier.py) — абстракція транспорту (`BaseNotifier`) і консольний симулятор (`ConsoleNotifier`).
