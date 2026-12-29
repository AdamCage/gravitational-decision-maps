# Локальная установка gdm-estimators 0.57.0

[Готовый wheel](../output/wheels/gdm_estimators-0.57.0-py3-none-any.whl) для Python 3.13 занимает 34 142 байта. SHA-256 файла равен `947b219c00803e786df7d9e1e1a3dda6dd3f6085741f7a5e3a4a2d211d3dd224`. Сборка локальная. Поле Source в метаданных указывает на [репозиторий проекта](https://github.com/AdamCage/gravitational-decision-maps). Публикация пакета и создание тега в эту работу не входят.

К [интерфейсам 0.56.0](../regime_study/INSTALL.md) добавлены [признаки и общий кодировщик](../gdm_estimators/packet.py), [классификация пакетов](../gdm_estimators/roster.py) и [экспорт обученной модели в NPZ](../gdm_estimators/portable.py). Wheel содержит код. Для обучения на своих окнах не нужны файлы исследований или GPU. Веса обученной модели и данные участников в пакет не включены.

## Установка

Из корня проекта в PowerShell можно создать отдельное окружение. Для разрешения зависимостей требуется доступ к индексу Python или заполненный локальный кэш.

```powershell
Get-FileHash -Algorithm SHA256 output/wheels/gdm_estimators-0.57.0-py3-none-any.whl
uv venv --python 3.13 .research/placement/env
uv pip install --python .research/placement/env/Scripts/python.exe output/wheels/gdm_estimators-0.57.0-py3-none-any.whl
.research/placement/env/Scripts/python.exe -I -c "from importlib.metadata import version; from gdm_estimators.portable import PacketSnapshot; print(version('gdm-estimators'), PacketSnapshot.__name__)"
```

Ожидается `0.57.0 PacketSnapshot`. В Linux и macOS путь к интерпретатору в виртуальном окружении оканчивается на `bin/python`. В готовой среде с pip можно выполнить `python -m pip install output/wheels/gdm_estimators-0.57.0-py3-none-any.whl`. Зафиксированы прямые зависимости NumPy 2.3.2, SciPy 1.15.2, scikit-learn 1.8.0 и threadpoolctl 3.6.0.

## Три передатчика по два бита

В примере на искусственных данных обучаются одна общая модель передатчика и один приёмник. Три позиции при обучении идут в известном порядке. История и запросы нового сеанса используют одну и ту же перестановку слотов. Для каждого окна передатчик работает только со своим акселерометром. Запускайте пример в отдельной рабочей папке, где можно записать `snapshot.npz`.

```python
import numpy as np
from gdm_estimators.packet import PacketEncoder, features
from gdm_estimators.portable import PacketSnapshot

rng = np.random.default_rng(4113)
people = np.repeat([1, 2, 3], 40)
y = np.tile([0, 1, 2, 3], 30)
train = rng.normal(size=(3, 120, 32, 3))
train[:, :, :, 2] += y[None, :, None]
x = features(train)
encoder = PacketEncoder(leaves=8, starts=2, passes=2).fit(x, y, subjects=people)
receiver = encoder.receiver(x, y, subjects=people)
model = PacketSnapshot.from_fitted(encoder, receiver, samples=32)
model.save("snapshot.npz")
loaded = PacketSnapshot.load("snapshot.npz")

session = rng.normal(size=(3, 150, 32, 3))
packets = np.column_stack([loaded.encode(session[i]) for i in (1, 2, 0)])
history, queries = packets[:64], packets[64:]
labels = loaded.predict(queries, history=history)
assert packets.shape == (150, 3) and np.isin(packets, [0, 1, 2, 3]).all()
assert labels.shape == (86,)
```

Каждый столбец `packets` содержит целые символы 0–3. Для различения четырёх символов достаточно двух бит, для трёх датчиков требуется шесть бит полезной нагрузки на окно. Массив NumPy хранит обычные целые числа. Упаковка в биты, синхронизация, адресация и сетевые заголовки не реализованы.

Вход обучения `train` имеет форму «датчик × окно × отсчёт × ось». Для автоматического выбора параметров приёмника нужны как минимум три обучающих участника, по два окна на участника и минимум два класса с неотрицательными целочисленными метками. Новая запись должна сохранять длину окна, частоту дискретизации, ориентацию осей и единицы измерения, принятые при обучении. По форме массива проверяются длина и число осей. Передатчик `encode` обрабатывает один датчик в форме `[число окон, отсчёты, 3]`.

Приёмник получает отдельные 64 строки истории без меток, затем 86 запросов. История не должна включать запросы. Идентификатор участника, исходный порядок датчиков и метки новой сессии для предсказания не нужны. При смене соответствия слотов требуется собрать историю заново. Без истории можно вызвать `loaded.predict(queries)`. Модель усреднит свидетельства с равными начальными весами назначений и профилей. Для вероятностей классов в порядке `loaded.classes` служит `loaded.predict_proba(queries, history=history)`.

`PacketSnapshot` хранит только числовые массивы и загружается с `allow_pickle=False`. Для обучения заново требуются исходные обучающие примеры. Загруженная копия предназначена для предсказания. Этот пример проверяет интерфейс и согласованность представлений. Выводы об эффективности требуют отдельной оценки с разделением людей.

## Пересборка и проверка

[Сборщик](wheel.py) использует шаблон `tools.build_estimators.CONFIG` и отдельный временный каталог. Из корня проекта с установленными зависимостями выполните следующие команды.

```powershell
.venv/Scripts/python -B -m placement_study.wheel --check --smoke
.venv/Scripts/python -B -m unittest -v tests.test_placement_wheel tests.test_placement_estimator
```

Без ключа `--check` сборщик создаёт wheel 0.57.0 заново. Корневые `pyproject.toml`, `uv.lock` и предыдущая сборка 0.56.0 сохраняются. Проверка сверяет код, метаданные, список файлов, CRC и хеши RECORD. Затем `uv pip install --offline --no-deps --target` устанавливает пакет в пустой временный каталог. Интерпретатор запускается с `-I` вне дерева проекта и получает зависимости из подготовленной проектной среды. Проверяются пути всех импортированных модулей, обучение, сохранение и загрузка NPZ, локальные коды, все 64 возможные тройки и шесть перестановок слотов.

Проверено на CPython 3.13.1 и uv 0.12.5. Отдельно проверена установка со всеми зависимостями в новое виртуальное окружение и запуск приведённого примера в этом окружении.
