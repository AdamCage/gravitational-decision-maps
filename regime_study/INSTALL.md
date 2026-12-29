# Локальная установка gdm-estimators 0.56.0

[Готовый wheel](../output/wheels/gdm_estimators-0.56.0-py3-none-any.whl) для CPython 3.13 занимает 27 116 байт. Контрольная сумма SHA-256 равна `a9a5261a2b03bca3eea8f88a1365fceaeb9b24c647f940467ec55aab24ffa582`. Это локальная сборка. Ссылка Source в метаданных ведёт на [репозиторий проекта](https://github.com/AdamCage/gravitational-decision-maps). Пакет с этим номером версии не публиковался в рамках этой работы.

Пакет содержит [RegimeScoreRepair](../gdm_estimators/regime.py), [IntervalGapClassifier](../gdm_estimators/gap.py) и предыдущие модели. Для использования из отдельной программы достаточно установить wheel вместе с зависимостями. Исходники исследований, обучающие наборы и GPU не нужны. Для обучения первой модели нужны парные векторы оценок. Для второй требуются эталонные классы и признаки принадлежности каждой калибровочной строки одному из двух режимов.

## Установка в отдельное окружение

Из корня репозитория в PowerShell выполните команды ниже. Первая строка позволяет сверить контрольную сумму. Для установки зависимостей требуется доступ к индексу Python или локальный кэш со всеми пакетами.

```powershell
Get-FileHash -Algorithm SHA256 output/wheels/gdm_estimators-0.56.0-py3-none-any.whl
uv venv --python 3.13 .research/regime/env
uv pip install --python .research/regime/env/Scripts/python.exe output/wheels/gdm_estimators-0.56.0-py3-none-any.whl
.research/regime/env/Scripts/python.exe -I -c "from importlib.metadata import version; from gdm_estimators.regime import RegimeScoreRepair; from gdm_estimators.gap import IntervalGapClassifier; print(version('gdm-estimators'), RegimeScoreRepair.names, IntervalGapClassifier.__name__)"
```

Версия должна быть `0.56.0`. Модель различает пять действий в порядке `raw`, `inverse`, `context`, `remixed`, `linear`. Пакет фиксирует NumPy 2.3.2, SciPy 1.15.2, scikit-learn 1.8.0 и threadpoolctl 3.6.0. В среде с установленным pip достаточно команды `python -m pip install output/wheels/gdm_estimators-0.56.0-py3-none-any.whl`. Для Linux и macOS путь к интерпретатору в виртуальном окружении оканчивается на `bin/python`.

## Восстановление оценок по парным измерениям

До возникновения помехи отправитель стандартизует вектор оценок каждого объекта. В каждой паре первая строка соответствует принятому вектору, вторая — его чистому эталону с тем же порядком классов. Ниже подготовлены 512 пар для обучения экспертов, 128 отдельных пар для калибровки выбора и одно окно из 64 новых векторов.

```python
import numpy as np
from gdm_estimators import encode_scores
from gdm_estimators.regime import RegimeScoreRepair

rng = np.random.default_rng(4113)
z = encode_scores(rng.normal(size=(704, 14)))
bank = np.eye(14) + .25 * np.roll(np.eye(14), 1, axis=1)
idx = np.argsort(rng.random(z.shape), axis=1)[:, :2]
a = rng.uniform(1, 8, (len(z), 2)) * rng.choice([-1., 1.], (len(z), 2))
x = z + np.einsum("ni,nij->nj", a, bank[idx])

model = RegimeScoreRepair(random_state=541).fit(
    x[:512], z[:512], validation=(x[512:640], z[512:640]))
scores, route = model.restore(x[640:], output_dtype=np.float32)
classes = model.predict(x[640:])
np.testing.assert_array_equal(classes, scores.argmax(axis=1))
print(scores.shape, model.names, np.bincount(route.action, minlength=5))
```

Для применения подайте один целостный блок за вызов. Метод для каждой строки выбирается по остальным строкам того же блока. Поэтому решение зависит от границ окна. Если поступил единственный объект, метод оставляет его без коррекции. После приёма повторная стандартизация удалит часть информации о помехе. Пример проверяет вызов API. Оценивать качество на собственных данных следует в сопоставлении с исходными оценками и лучшим фиксированным корректором, в том числе при изменении канала. [Архивная проверка](ARCHIVED.md) показывает, почему это важно.

## Классификация по отрыву двух лидеров

`IntervalGapClassifier` работает с двумя или более столбцами числовых оценок. Значения `y` — целочисленные индексы классов от нуля. Массив `regime` задаёт режим 0 или 1 только при обучении. Для применения нужен один блок наблюдаемых оценок с прежним порядком классов. Ниже один и тот же объект с оценками [1, 0] получает разные решения в зависимости от двух соседних строк.

```python
from gdm_estimators.gap import IntervalGapClassifier

x = [[1, 0], [1, 0], [2, 0], [4, 0], [5, 0], [6, 0]]
model = IntervalGapClassifier().fit(
    x, [1, 1, 0, 0, 0, 0], regime=[0, 0, 0, 1, 1, 1])
low = [[1, 0], [1, 0], [2, 0]]
high = [[1, 0], [5, 0], [6, 0]]
assert model.predict(low).tolist() == [1, 1, 0]
assert model.predict(high).tolist() == [0, 0, 0]
decision = model.decide(high)
print(decision.labels, decision.regime, decision.switched, decision.fraction)
```

Модель выбирает интервал отрыва по максимальному различию долей в двух калибровочных режимах. Для каждой строки окна режим оценивается по остальным строкам. Величина отрыва равна половине разности двух наибольших оценок. Если она не превышает порога выбранного режима, второе место становится первым. В точности равные оценки упорядочиваются по меньшему номеру столбца. При равных вычисленных расстояниях до долей режимов выбирается 0. Округление float64 способно нарушить математически точное равенство расстояний.

Если окно состоит из одной строки или обученные доли совпадают, используется порог по объединённой калибровке, `regime` равен −1 и `fraction` равна NaN. Объединённое правило `predict_pooled` тоже может переключить лидеров. Данный классификатор возвращает номера классов, полные векторы он не восстанавливает. Синтетический пример показывает механику переключения. Для вывода о выигрыше на прикладной задаче нужны данные с разметкой режимов и независимый тест.

## Воспроизведение сборки и проверка изоляции

В проектной среде Python 3.13 с уже установленными зависимостями и uv 0.12.5 из корня проекта доступны следующие команды.

```powershell
.venv/Scripts/python -B -m regime_study.wheel --check --smoke
.venv/Scripts/python -B -m unittest -v tests.test_regime_wheel tests.test_regime_gap
```

[Сборщик](wheel.py) использует отдельный временный каталог. Команда `.venv/Scripts/python -B -m regime_study.wheel --smoke` без `--check` также пересобирает wheel локально. Корневые `pyproject.toml` и `uv.lock` не меняются. Импорт старого модуля `paired_study.profiles` внутри пакета перенаправлен на включённую копию `_profiles.py`.

[Проверка](../tests/test_regime_wheel.py) сравнивает содержимое модулей с исходниками, проверяет версию, метаданные и контрольные суммы. Для проверки импорта запускается `uv pip install --offline --no-deps --target` в отдельную папку, затем проектный интерпретатор с `-I` из временной рабочей директории. Импорт всех модулей оценивателя проверяется по физическим путям файлов. На синтетических данных проверены обучение, форма 64 × 14, совпадение лидера при float16, float32 и float64, сохранение чистого окна и возврат одиночной строки. Флаг `--no-deps` в этой проверке опирается на библиотеки уже подготовленной среды.

Та же изолированная проверка обучает `IntervalGapClassifier` и сравнивает ответы на двух окнах. [Отдельные тесты](../tests/test_regime_gap.py) сверяют поиск интервала и порога с исчерпывающим перебором на малых выборках, проверяют разрешение ничьих, исключение собственной строки, одиночный запрос, нулевой контраст и обработку неверных данных.
