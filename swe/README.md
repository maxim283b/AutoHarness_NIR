# Эксперимент H0, H1 и H2

## Проверка трёх прогонов SWE-bench Pro

Из корня репозитория запустите `python3 verify_results.py`. Модуль [repeats.py](improved_v2/repeats.py) обрабатывает [360 итоговых запусков](../results/benchmarks/runs.csv) и сохраняет группировку повторов по задачам при расчёте интервалов. [Сводка и условия отбора](../results/benchmarks/) содержат результаты трёх прогонов.

При наличии локальных архивов `swe-bench-test-1.tar.gz`, `swe-bench-test-2.tar.gz` и `vm-results.tar.gz` таблицу можно собрать заново.

```sh
python3 swe/improved_v2/export_repeats.py /path/to/test-archives-20261207 > runs.local.csv
diff results/benchmarks/runs.csv runs.local.csv
```

## Поиск на SWE-bench Pro

- [run.py](improved_v2/run.py) задаёт порядок поиска и проверки. [manifest.json](improved_v2/manifest.json) фиксирует задачи. [H1.yaml](improved_v2/H1.yaml) и [H2.yaml](improved_v2/H2.yaml) различаются флагом `improved_autosaddler_v2`.
- [Патч AutoSaddler](improved_v2/autosaddler-v2-extension.patch) добавляет журнал и выборку прошлых попыток. [opencode_prompt_pack.py](experiments/autosaddler_reproduction/opencode_prompt_pack.py) передаёт записи оптимизатору и задаёт формат разбора.
- [analyze.py](improved_v2/analyze.py) проверяет исходный план. [final_alternative.py](improved_v2/final_alternative.py) отдельно оценивает кандидата, набравшего столько же баллов, сколько H0.
- [paired.py](improved_v2/paired.py) сравнивает версии на одних и тех же задачах. Модуль используют оба анализа и [проверка опубликованных результатов](../verify_results.py).

## Тесты без вызовов моделей

Из корня репозитория в Linux или macOS с Git и Python 3.12 выполните команды ниже. Патч применяется один раз к указанной версии AutoSaddler.

```sh
git clone --filter=blob:none https://github.com/microsoft/AutoSaddler.git third_party/AutoSaddler
git -C third_party/AutoSaddler checkout --detach e841543ce6cf6bdf690e65134b12a829ec9f66d1
git -C third_party/AutoSaddler apply ../../swe/improved_v2/autosaddler-v2-extension.patch

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r swe/requirements-test.txt
cd swe
PYTHONPATH="$PWD:$PWD/../third_party/AutoSaddler/src" python -m pytest -q experiments/autosaddler_reproduction/tests
```

Тесты используют небольшие локальные примеры и подменяют внешние службы. Они проверяют отбор кандидатов, передачу журнала, подсчёт токенов и восстановление оценки.

## Дополнительные счётчики первого прогона SWE

В [counts.csv](../results/improved_autosaddler_v2/counts.csv) для каждой задачи и версии есть балл, расход токенов и число вызовов модели. Столбцы `test_warnings` и `edit_errors` содержат число предупреждений о правке тестов и ошибок инструмента редактирования.

[export_counts.py](improved_v2/export_counts.py) заново строит таблицу при наличии локального архива. Он читает `step_finish` только в итоговых запусках, включает чтение и запись кэша во входные токены и сверяет суммы с `result.json`.

```sh
python3 swe/improved_v2/export_counts.py /path/to/improved_v2_campaign > counts.local.csv
diff results/improved_autosaddler_v2/counts.csv counts.local.csv
```

## Что требуется для повторного поиска на SWE

Полный запуск требует доступа к обеим моделям, Docker с поддержкой Linux AMD64, исходного OpenCode 1.19.5, SDK и образов для сборки и проверки. В Git нет бинарных файлов, сырых журналов и данных [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro). В [fullsource](fullsource/) хранятся идентификаторы образов и образец параметров машины.

Исходный запуск привязан к [контрольным суммам файлов](improved_v2/freeze.json) и Git-ревизии H0. Состояние адаптера на момент эксперимента доступно в [коммите 7c02a38](https://github.com/maxim283b/AutoHarness_NIR/tree/7c02a38efecac29246a9c2809868945f4ea1e8f2/swe). В текущей версии исправлен выбор инструкций для тестового режима. Контрольные суммы исходного опыта сохранены.

Для нового поиска используйте отдельную копию проекта. Подготовьте исходники H0 в `tbv7/experiments/autosaddler_reproduction/harness_seed`, SDK в `swe/third_party/opencode-plugin-sdk-1.19.5-linux` и корпус в `third_party/experiment_data/swe_bench_pro_v1.jsonl`. Заполните локальный `swe/fullsource/host-lock.json` и задайте `storage.run_root` в обоих YAML. Для выбора рабочего пространства через монитор служит переменная `AUTOSADDLER_OPENCODE_ORGS`.

В новой копии сохраните исходный `freeze.json` отдельно перед созданием собственного плана. После подготовки окружения из каталога `swe` выполните команды ниже. Последняя запускает платные обращения к моделям.

```sh
export PYTHONPATH="$PWD:$PWD/../third_party/AutoSaddler/src"
python -m improved_v2.run freeze
python -m improved_v2.run verify
python -m improved_v2.run run
```

Поиск следует исходному правилу выбора. Повторный запуск может дать другие патчи и оценки. Альтернативный H2 из опубликованной таблицы оценивали отдельно.
