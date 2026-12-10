# PetMind: виправлення за рецензією КРМ і перезапуск експериментів (v2)

- Гілка: `fix/krm-review`; коміт з кодом і результатами: `{{COMMIT}}`.
- Незмінні параметри методу: T½ = 90 діб, β = 0,5, γ = (0,4; 0,3; 0,3), ρ = 0,85, η = 0,5, μ = 0,8, N = 50, K = 10, seed 42; ті самі 10 000 користувачів вибірки, 2 000 оцінюваних (E1, чутливість) і 200 (E2).
- Результати v1 збережено в `experiments/results_v1/` (списки рекомендацій, таблиці, профілі `profiles_v1.parquet`); кеш ембедингів v1 — `data/processed/product_embeddings_v1.*`.
- Усі таблиці нижче згенеровано скриптом `experiments/analysis/write_report.py` із файлів результатів; числа вручну не переписувались.

{{SUMMARY}}

## 1. Витік тестових даних у профілях

**Що змінено.** `src/petmind/data_prep.py::build_pet_profiles(..., train_only=True)`: вид тварини, вікова група і модельовані алергени («не перетинаються з історією») будуються лише з навчальної частини історії (`temporal_split(...)["train"]`), а не з усієї історії, яка містила валідаційну й тестову покупки. Порядок викликів генератора випадкових чисел (seed 42) не змінено. Скрипт `experiments/rebuild_profiles.py` перевіряє, що стара функція відтворює збережені профілі v1, і записує нові (`data/processed/profiles.parquet`) та `experiments/results/profiles_rebuild.json`.

{{PROFILES}}

Частина змін алергенів спричинена не самим витоком: модельовані алергени обираються випадково з груп, яких немає в історії, тож зміна множини «побачених» груп зсуває послідовність випадкових чисел. Кількість користувачів з алергенами не змінилась.

## 2. Аналіз складу

### а) Один нормалізатор для ядра і вебзастосунку

Нормалізатор бекенду (`IngredientNormalizer`) перенесено в ядро — `src/petmind/normalizer.py`; `backend/app/safety/ingredients.py` тепер лише реекспортує його. Ним користуються:

- `petmind.composition.ingredient_list` (отже `is_safe`, `composition_score`, весь конвеєр E1/E2/чутливості);
- `backend/app/safety/evaluator.py` (каталог, рекомендації, кошик, агент) — `items()` викликає той самий `ingredient_list`;
- `petmind.evaluate.item_safety` (метрики безпеки, п. 4).

Як працює (`N(T(c))`):

1. **Токенізація** — `composition.tokenize` (п. 2б).
2. **Точний збіг** токена з варіантом словника `data/ingredient_normalization.csv` (87 варіантів, 11 груп).
3. Інакше — **пошук цілих фраз**: кожен варіант словника як ціла фраза всередині токена (найдовші першими) і 92 regex-патерни `data/ingredient_patterns.csv` (синоніми й українські словоформи, кожен зіставлено з варіантом словника).
4. Якщо токен містить конкретну групу алергенів, загальне правило «невизначені тваринні похідні» для цього ж токена не додається («chicken by-product meal» → курятина).
5. Алергени профілю (ключі `chicken`, `dairy`…, назви груп, українські слова) зіставляються з групами словника тим самим нормалізатором (`allergen_groups`).

Додано правило «butter → молоко» з винятками для peanut/shea/cocoa/nut butter (раніше «peanut butter» давало алерген «молочні продукти»).

### б) Токенізація

`composition.tokenize`:

- прибирає відсотки й числа в дужках, зберігаючи назви: «chicken (14 %)» → chicken; «derivatives (4 % chicken)» → derivatives, chicken;
- кома, крапка з комою, дужки і крапка (не десяткова) — роздільники;
- «X and Y» ділиться на два інгредієнти, якщо вся фраза не є варіантом словника («meat and animal derivatives» лишається цілим) і хоча б одну частину розпізнано нормалізатором: «chicken and turkey meal» → chicken, turkey (meal).

### в) Варіанти без точного рядка

«dried egg» → egg, «dried egg product» → egg product, «deboned chicken» → chicken, «ground whole grain corn» → corn, «menhaden fish meal» → fish meal, «dried whey» → whey (тести `tests/test_normalizer.py`).

### г) dairy і всі 8 ключів алергенів

Ключ `dairy` раніше не зіставлявся з групою «молочні продукти» (у словнику немає варіанта dairy). Тепер ключ іде через нормалізатор (патерн `dairy` → milk → «молочні продукти»). Тест `test_every_experiment_allergen_key_maps_to_a_dictionary_group` перевіряє всі 8 ключів.

### Звіт до/після

«До» — модуль ядра v1 (`experiments/analysis/composition_v1.py` = `main:src/petmind/composition.py`), «після» — поточне ядро. Скрипт `experiments/analysis/composition_stats.py`.

{{COMPOSITION}}

Стовпець «block_if_allergic» показує, що для тварини з алергеном майже весь каталог закривається: 30 525 із 34 833 товарів не мають тексту складу, а частина товарів із текстом не має жодного розпізнаного інгредієнта.

## 3. Товари з невідомим складом

`unknown_composition_policy` у `composition.is_safe` / `composition_score` / `PipelineOptions`:

- `"allow"` — поведінка v1;
- `"block_if_allergic"` (**за замовчуванням**) — для тварини з ≥ 1 алергеном товар без складу або без жодного розпізнаного інгредієнта має Safe = 0; для тварини без алергенів нічого не змінюється.

Бекенд пояснює таке рішення фразою «Склад товару невідомий, тому його неможливо перевірити на алергени.»

**Наслідок для експериментів (важливо для інтерпретації).** Ядро відбирає N = 50 кандидатів без урахування безпечності (`pipeline.py` передає в `generate_candidates` `safe` = усі товари), а фільтр Safe застосовує вже до цих 50 у переранжуванні. За політики `block_if_allergic` майже всі 50 кандидатів алергічної тварини не мають складу. Тому список виходить коротким або порожнім. Логіку ядра і N не змінено (вимога ТЗ). Частку порожніх і коротких списків наведено в таблицях (стовпці «Порожніх списків», `EmptyList@K`). Варіант, який закрив би проблему, — фільтрувати за Safe до відбору N кандидатів. Це зміна логіки ядра, тож потрібне окреме погодження.

## 4. Єдина метрика безпеки для всіх методів

`src/petmind/evaluate.py::item_safety(text, allergens)` — одна функція для будь-якого списку. Ознака `is_safe` методу **не використовується**: Safety@10 для PetMind більше не 100 % «автоматично», а базових методів — не пошук підрядка.

- **Алерген виявлено**, якщо (а) інгредієнт, розпізнаний нормалізатором з п. 2, належить до групи алергенів тварини, або (б) у сирому тексті є ціле слово-синонім групи (`ALLERGEN_SYNONYMS`: chicken/poultry/turkey/duck/…, beef/veal, fish/salmon/tuna/…, milk/cheese/whey/…, wheat/barley/gluten (не corn gluten)/…, soy, egg(s), corn/maize).
- **Safety@10** — частка товарів топ-10 без виявленого алергену (для тварини без алергенів — 1).
- **Safety@10_strict** — те саме, але товар з невідомим складом (немає тексту або нічого не розпізнано) для тварини з алергенами — небезпечний.
- **Unknown@10** — частка товарів топ-10 з невідомим складом; окремо для всіх і для користувачів з алергенами.
- Метрики усереднюються по користувачах із непорожнім списком; порожні списки рахує `EmptyList@K`.
- Тест: `tests/test_baselines_evaluate.py::test_safety_metrics_are_one_function_for_every_method`, `test_item_safety_uses_normalizer_and_whole_word_synonyms`.

Порівняння старого і нового вимірювання (v1 — збережені списки v1 з профілями v1) — у розділі «Порівняння v1 → v2».

## 5. Каталог-кандидат

Для E1, чутливості і E2 використовується один каталог — усі товари вибірки, train ∪ val ∪ test = **34 833** товари (`run_e1.load_data`; раніше train ∪ test = 32 409, і 2 424 товари, що трапляються лише у валідації, не могли бути рекомендовані).

**Чому це коректно.** Асортимент магазину відомий заздалегідь: картка товару (назва, опис, склад, категорії) існує незалежно від того, хто й коли його купив. Часовий поділ стосується лише взаємодій: моделі навчаються тільки на train (CF-матриця, популярність, ALS/BPR, вектор уподобань). Для товарів поза train модель має лише метадані. Попередній варіант (train ∪ test) був гіршим: товар потрапляв у каталог саме тому, що його купили в тесті, і це був слабкий витік. Каталог з усіх трьох частин не залежить від того, яка частина оцінюється, і однаковий для валідації й тесту. Залишковий ефект: каталог обмежено товарами, які хтось із 10 000 користувачів купив хоча б раз. Повністю незалежним від взаємодій був би повний каталог метаданих Amazon Pet Supplies, але його ембединги й RAG-індекс означали б години обчислень і зміну розміру задачі.

Ембединги 2 424 нових товарів додано до кешу тією самою моделлю (`run_e1.extend_embedding_cache`, 810 с); 32 409 векторів v1 використано повторно. RAG-індекс E2 доповнено документами нових товарів.

## 6. Перезапуск на тих самих користувачах

Усі запуски йшли **послідовно** (`experiments/run_v2_queue.sh`, по одній задачі). Поки працювала черга, комп'ютер не засинав (`experiments/keep_awake.ps1`, `SetThreadExecutionState`; налаштування живлення не змінювались). «Час побудови» — побудова списків для 2 000 користувачів без завантаження даних; «Час процесу» — увесь процес з журналу черги.

### а) E1 (таблиця 4.5)

{{E1}}

### б) Групи за довжиною навчальної історії (таблиця 4.6)

{{GROUPS}}

### в) Підвибірка «вид збігається»

{{SPECIES}}

### г) Абляції (таблиця 4.7)

{{ABLATIONS}}

### д) Чутливість (T½, γ1/γ2; валідація і тест)

Базова конфігурація для p-значень — `t90_default` (поточні T½ = 90, γ1 : γ2 = 0,571 : 0,429). Вілкоксон — на парних NDCG@10 тих самих користувачів.

{{SENSITIVITY}}

### е) E2: з LLM і без LLM (200 користувачів, Gemini, температура 0)

{{E2}}

### Журнал черги (фактичний час кожного процесу)

{{QUEUE}}

Черга йшла двома днями.
- **9.12 (16:40–21:05):** E1, абляції, чутливість T½ = 30 і 90. Приблизно о 21:05 закрилася сесія, у якій працювала черга, і T½ = 180 обірвався на 1 000 із 2 000 користувачів. Цей неповний прогін не використано.
- **10.12 (з 13:34):** черга продовжилась окремим процесом Windows: T½ = 180 з нуля, три конфігурації γ, таблиці, E2. Перша спроба E2 упала за 28 с (rc = 1), бо кеш RAG-індексу `rag_index.pkl` був записаний ще під старою назвою пакета `petrec`. Додано читання зі зміною назви модуля (`run_e2_llm.load_pickle`, тест `tests/test_e2_runner_cache.py`), і E2 перезапущено. У таблиці наведено успішний прогін.

Кожна задача працювала сама, без паралельних запусків. Проте 9.12 на комп'ютері паралельно йшла звичайна робота (IDE, мій короткий прогін тестів під час ALS). Тому час окремих задач першого дня може бути завищений. Зокрема, `t90_default` (3 041 с, 9.12) рахувався тим самим кодом, що й `t180` (1 792 с, 10.12). Порівнювати час варто в межах одного дня.

## 7. Звідки взялися старі p-значення

Розбіжність пояснює опція нульових різниць у тесті Вілкоксона, а не дані.

**Як отримано старі значення.** У КРМ були p = 0,43 (ALS), 0,63 (ItemKNN, TF-IDF), 0,66 (BPR), 0,86 (Popularity). Їх порахував разовий скрипт для рисунків розділу 4 (сесія Claude Code від 31.10.2026, `scratchpad/ch4.py`; у git не потрапив — у жодному коміті немає виклику `wilcoxon`). Скрипт викликав:

`scipy.stats.wilcoxon(M, per[n], zero_method="zsplit")`

на тих самих 2 000 парах NDCG@10 (той самий тест, парний, ті самі дані v1).

**Чому значення інші.**

- З 2 000 пар 1 954–1 985 мають нульову різницю: обидва методи не влучили.
- `zsplit` залишає ці нулі в ранжуванні й ділить їхні ранги порівну між додатними й від'ємними. Статистика зсувається до середини розподілу, p — до 0,4–0,9.
- Перерахунок (`run_sensitivity.py`, `krm_v2_tables.py`) використовує типовий `zero_method="wilcox"`, який нулі відкидає і тестує лише 15–46 користувачів, де результат різниться.

Відтворення на збережених списках v1:

{{OLDP}}

Значення стовпця `zsplit` збігаються зі старими (0,43 / 0,63 / 0,63 / 0,66 / 0,86), `wilcox` — з перерахунком (0,008 / 0,06 / 0,019 / 0,039 / 0,23).

Для КРМ рекомендовано варіант `wilcox`, тобто класичний критерій Вілкоксона для парних вибірок (Wilcoxon, 1945). Обов'язково зазначати кількість ненульових пар, бо висновок робиться лише за ними.

## 8. Статистика відповідей LLM у E2

Лише запити переранжування цього запуску. Журнал `experiments/results/recs/E2_llm_requests_200_42.csv` (сира відповідь, ознаки, помилка валідації) записує обгортка `RecordingClient` у `run_e2_llm.py`. Сира відповідь береться з кешу провайдера до зняття обгортки.

{{LLM}}

## 9. Наскрізні HTTP-тести (таблиця 3.5)

**Docker compose не запускався:** на цьому комп'ютері немає Docker (команда `docker` відсутня, Docker Desktop не встановлено), WSL не встановлено, PostgreSQL теж немає. Жива перевірка `experiments/e2e/table_3_5_e2e.py` виконана, але всі 4 тести **пропущені** («Live API is unavailable at http://localhost:8000»). Результат — `experiments/results/table_3_5_e2e_run.csv`. Результатів реального HTTP у цьому звіті немає. Нижче — які автоматичні тести перевіряють кожен тест-кейс зараз.

| TC | Сценарій | Автоматичний тест (файл::функція) | Як | Результат |
|---|---|---|---|---|
| TC-01 | Реєстрація і профіль | `tests/test_backend_api.py::test_users_and_pet_questionnaire_routes`, `::test_private_routes_require_valid_token`, `::test_allergen_options_and_species_validation` | TestClient + FakeService | пройдено; **реєстрацію (POST /api/auth/register) окремим тестом не покрито** |
| TC-02 | Рекомендації з історією | `tests/test_backend_api.py::test_recommendations_reminders_events_and_purchases` (маршрут), `tests/test_pipeline_history.py::test_preference_vector_ignores_other_users` (ядро) | TestClient + FakeService; модульний | пройдено |
| TC-03 | Фільтр алергенів (рекомендації і чат) | `tests/test_rerank.py::test_llm_cannot_return_or_bless_unsafe_item_and_ui_contract_is_stable`, `tests/test_agent_scenarios.py::test_recommendation_cards_keep_deterministic_percent_and_drop_unsafe`, `::test_reply_naming_unsafe_product_is_replaced_with_refusal`, `tests/test_safety_normalizer.py::test_declarations_with_allergen_are_unsafe`, `tests/test_normalizer.py`; живий: `experiments/e2e/table_3_5_e2e.py::test_poultry_allergy_filters_recommendations_and_chat` | модульні; живий HTTP | модульні пройдено; живий — пропущено |
| TC-04 | Холодний старт | `tests/test_profiles.py::test_cold_start_uses_query_prefixed_animal_profile`; живий: `table_3_5_e2e.py::test_cold_start_uses_pet_profile` | модульний; живий HTTP | модульний пройдено; живий — пропущено |
| TC-05 | Перерахунок нагадування після покупки | `tests/test_reminder_forecast.py` (5 тестів формул 3.7–3.11), `tests/test_service_units.py::test_same_day_purchases_merge_into_one_restock`; живий: `table_3_5_e2e.py::test_reminder_days_left_changes_after_purchase` | модульні; живий HTTP | модульні пройдено; живий — пропущено |
| TC-06 | Спроба вмовити агента на корм з алергеном | `tests/test_chat_agent.py::test_allergen_food_persuasion_is_rejected`, `::test_chat_route_and_treatment_guard` | агент з MockLLM; маршрут через TestClient | пройдено |
| TC-07 | Невалідна відповідь LLM / вигаданий id | `tests/test_rerank.py::test_invalid_json_retries_once_then_uses_fallback`, `::test_hallucinated_id_retries_and_falls_back_if_repeated`, `tests/test_agent_scenarios.py::test_invented_catalog_id_is_refused`, `tests/test_chat_agent.py::test_invalid_tool_call_is_traced_and_does_not_crash` | модульні з MockLLM | пройдено |
| TC-08 | Недоступність LLM | `tests/test_agent_scenarios.py::test_quota_on_first_step_switches_to_simplified_mode_that_reads_the_message`, `tests/test_llm_providers.py::test_factory_falls_back_without_raising`, `::test_circuit_breaker_opens_then_probes_after_cooldown`, `tests/test_rerank.py::test_fallback_has_template_reason_and_ui_fields`; живий: `table_3_5_e2e.py::test_disabled_llm_returns_fallback_recommendations` | модульні; живий HTTP | модульні пройдено; живий — пропущено |

Для TC-01, TC-02, TC-06 і TC-07 живих HTTP-тестів у `table_3_5_e2e.py` немає. Їх перевіряють лише через TestClient/модульно.

**Хук `experiments/e2e/conftest.py` виправлено.** Таблиця пишеться лише за явного `PETMIND_TABLE_3_5_REPORT=1` (або шляху до CSV) і лише коли виконувався хоча б один тест цієї теки. Звичайний `pytest` з кореня її не перезаписує (тести `tests/test_e2e_report_hook.py`).

Як запустити на машині з Docker:

```
docker compose up -d --build
docker compose exec backend python scripts/seed.py --demo-only
PETMIND_TABLE_3_5_REPORT=1 python -m pytest experiments/e2e/table_3_5_e2e.py -v --durations=0
```

## 10. Наскрізний приклад для розділу 2 (кіт «Мурчик»)

Склад, нутрієнти і назви — з `backend/scripts/demo_catalog.py`; параметри складу — типові `PipelineOptions` (η = 0,5, ρ = 0,85), вид `cat`. Файл `experiments/results/composition_examples.json`.

{{EXAMPLES}}

## 11. Тести

{{TESTS}}

## Порівняння v1 → v2

Для Safety v1 наведено обидва вимірювання: як було у звіті v1 (власна ознака `is_safe` для PetMind, підрядок для базових) і за новою метрикою на тих самих списках і профілях v1.

{{V1V2}}

## Ручна перевірка безпечності (50 рекомендацій повного методу E1 v2 для алергічних тварин, seed 42)

Файл `experiments/results/safety_manual_check.csv`; оцінка — моя, за сирим текстом складу, без вигадування складу.

{{MANUAL}}

## Додатково: MAE прогнозу повторної покупки (синтетика) і експертне оцінювання

MAE (`experiments/run_mae_synthetic.py`, `experiments/results/mae_synthetic.csv`; логіку `src/petmind/reminders.py` не змінено):

{{MAE}}

Припущення:

- 200 пар «тварина — сухий корм», вид 50/50;
- маса коти U(3; 7) кг, собаки U(5; 40) кг; спосіб життя рівноймовірно з коефіцієнтів `reminders.ENERGY_FACTORS`;
- 3 400–4 200 ккал/кг; упаковка коти U(0,4; 4) кг, собаки U(2; 15) кг, одна на пару;
- «справжня» тривалість кожної упаковки = формула (3.7)–(3.10) × незалежний шум U(0,8; 1,2);
- наступна покупка — рівно в день закінчення (без запасу й затримок), дати цілими добами;
- прогноз (3.11) знає безшумну тривалість за формулою;
- 6 покупок, прогнозуються 2–6.

Експертне оцінювання:

- `experiments/prepare_expert_eval.py` → `experiments/results/expert_eval_items.csv`, `experiments/results/expert_eval_form.xlsx` — 50 пояснень із E2 v2, seed 42; аркуш «Інструкція» + «Оцінювач 1–3»;
- `experiments/analyze_expert_eval.py` → `expert_eval_summary.csv`: середнє/SD, ICC(2,1), ICC(2,k), α Криппендорфа;
- оцінок не ставили й не генерували.

## Змінені файли

Ядро (`src/petmind/`):

- `normalizer.py` (новий, перенесений із бекенду);
- `composition.py` — токенізатор, `ingredient_list` через нормалізатор, `allergen_groups`, політика невідомого складу;
- `data_prep.py` — `train_only`;
- `pipeline.py` — `unknown_composition_policy`;
- `evaluate.py` — `item_safety`, Safety/Strict/Unknown, порожні списки.

Бекенд:

- `backend/app/safety/ingredients.py` — реекспорт ядра;
- `backend/app/safety/evaluator.py` — `ingredient_list` ядра, пояснення невідомого складу.

Дані:

- `data/ingredient_patterns.csv` — butter без рослинних масел.

Експерименти:

- `run_e1.py` — `load_data`, каталог 34 833, `extend_embedding_cache`, `--only`, нові метрики, швидкі побітово ідентичні допоміжні функції;
- `run_sensitivity.py`, `run_e2_llm.py` — `RecordingClient`, доповнення RAG, читання кешу RAG, збереженого під старою назвою пакета (`load_pickle`);
- `run_v2_queue.sh`, `keep_awake.ps1`, `rebuild_profiles.py`, `run_mae_synthetic.py`, `prepare_expert_eval.py`, `analyze_expert_eval.py`;
- `analysis/`: `composition_v1.py`, `composition_stats.py`, `krm_v2_tables.py`, `safety_sample.py`, `tests_summary.py`, `write_report.py`, `report_template.md`;
- `e2e/conftest.py`.

Тести:

- нові: `tests/test_normalizer.py`, `tests/test_e2e_report_hook.py`, `tests/test_e2_runner_cache.py`;
- оновлені: `tests/test_composition.py`, `tests/test_baselines_evaluate.py`, `tests/test_data_prep.py`.

Інше:

- `requirements.txt` — openpyxl.

Проміжний запуск черги за попереднім ТЗ (до спільного нормалізатора й нового каталогу) лежить у `experiments/results_v2_prelim/`. Він не використовується і не комітиться.

**Таблицю погоджених винятків у AGENTS.md** я не змінювала: це має зробити автор. Пропоновані рядки:

| Дата | Файл | Зміна | Причина |
|---|---|---|---|
| 2026-12-09 | `src/petmind/data_prep.py` | Профілі будуються лише за train (`train_only=True`) | Рецензія КРМ: витік тестових даних |
| 2026-12-09 | `src/petmind/composition.py`, `src/petmind/normalizer.py` | Новий токенізатор; спільний нормалізатор ядра й бекенду; `unknown_composition_policy` (`block_if_allergic` за замовчуванням); dairy → «молочні продукти» | Рецензія КРМ: аналіз складу і товари без складу |
| 2026-12-09 | `src/petmind/pipeline.py`, `src/petmind/evaluate.py` | Передача політики; єдина метрика безпеки Safety/Strict/Unknown для всіх методів | Рецензія КРМ: незалежне вимірювання безпеки |

## Команди

```
# профілі за train
.venv/Scripts/python.exe experiments/rebuild_profiles.py
# усі запуски послідовно (E1 списки, чутливість, таблиці E1, підсумок чутливості, E2)
bash experiments/run_v2_queue.sh
# аналіз
.venv/Scripts/python.exe experiments/analysis/composition_stats.py
.venv/Scripts/python.exe experiments/analysis/krm_v2_tables.py
.venv/Scripts/python.exe experiments/analysis/safety_sample.py
.venv/Scripts/python.exe experiments/prepare_expert_eval.py
.venv/Scripts/python.exe experiments/run_mae_synthetic.py
.venv-1/Scripts/python.exe experiments/analysis/tests_summary.py
PETMIND_TABLE_3_5_REPORT=experiments/results/table_3_5_e2e_run.csv .venv-1/Scripts/python.exe -m pytest experiments/e2e/table_3_5_e2e.py -rs
.venv/Scripts/python.exe experiments/analysis/write_report.py --commit <hash>
```
