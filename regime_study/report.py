"""Offline tables for the frozen pilot. Reads only results/{metrics,timing}.json."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median, quantiles


BASE = Path(__file__).resolve().parent
# Recorded on the second run. The decision manifest is deliberately not read here.
METRICS_SHA = "FBC86120D476A21C56B930AD64BA1D58E52255AFA6F8326D552DA11A0A5F806E"
DECISIONS_SHA = "DEDCF88AE7D9824A74C68DA958701E87DB919A98FC3306EB74ABA6F068611C31"
CELLS = {"isolet_ridge": "I-R", "isolet_logistic": "I-L",
         "fashion_ridge": "F-R", "fashion_logistic": "F-L"}
# Frozen ordering in channels.simulate, also used to concatenate window timings.
MODES = {
    "impulse": "1–3 импульса", "dense": "Гауссов шум", "rewired": "Новая матрица",
    "student": "Шум t₅", "mixture": "Оба шума в строке", "burst": "Всплеск с вероятностью ⅛",
    "weak": "Импульсы × 0,15", "clean": "Только float16", "multilink": "Две боковые связи",
    "clipped": "Обрезка до ±3", "correlated": "Амплитуда зависит от сигнала",
}
METHODS = {
    "raw": "Без коррекции", "inverse": "Инверсия и порог",
    "context": "Контекст оценок", "remixed": "Инверсия на шести режимах калибровки",
    "linear": "Линейный фильтр", "full_inverse": "Инверсия на 512 парах",
    "step1": "Один пороговый проход", "step2": "Два прохода", "step3": "Три прохода",
    "full_context": "Контекст на 512 парах", "full_linear": "Линейный фильтр на 512 парах",
    "sparse": "Разреженное восстановление", "neural": "Общий для координат перцептрон",
    "selected": "Выбор из 13 по калибровке", "single": "Выбор по текущей строке",
    "nearest": "Ближайший профиль окна", "energy": "Доля энергии двух пиков",
    "regression": "Регрессия выигрыша", "history": "Прошлое окно, тот же режим",
    "changing": "Прошлое окно, смена режима", "router": "Максимум худшего выигрыша",
}
ACTIONS = tuple(METHODS)[:5]
FIXED = tuple(METHODS)[:13]
WINDOW = ("nearest", "energy", "regression")
STRESS = tuple(k for k in MODES if k not in ("impulse", "dense", "clean"))
REPS = 5


def gate(mode, method):
    """One row per threshold test. All tests must pass within each family."""
    if mode == "primary":
        if method == "selected":
            return "primary", .5
        if method in FIXED:
            return "matched_fixed", .5
        if method in WINDOW:
            return "window", .5
    if method == "raw":
        if mode == "clean":
            return "clean", -.3
        if mode in STRESS:
            return "stress", -1.
    return "", None


def load():
    raw = (BASE / "results/metrics.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest().upper() != METRICS_SHA:
        raise ValueError("Metrics changed. Reassess the interpretation and the replay record.")
    doc = json.loads(raw)
    cells = doc["cells"]
    timings = json.loads((BASE / "results/timing.json").read_bytes())
    indexed = {(t["cell"], t["rep"]): t for t in timings}
    if (set(cells) != set(CELLS) or len(timings) != len(indexed) or
            set(indexed) != {(c, r) for c in CELLS for r in range(REPS)}):
        raise ValueError("Expected five timing records for each of four cells")
    for key, cell in cells.items():
        runs = [indexed[key, r] for r in range(REPS)]
        count = 4 if key.startswith("isolet_") else 16
        windows = [r["router_window_ms"] for r in runs]
        if any(len(w) != count * len(MODES) for w in windows):
            raise ValueError(f"{key} timing layout mismatch")
        times = {m: [x for w in windows for x in w[i*count:(i+1)*count]]
                 for i, m in enumerate(MODES)}
        times["primary"] = times["impulse"] + times["dense"]
        cell["timing"] = times
        cell["fit_all_s"] = [r["fit_all_s"] for r in runs]
        cell["actions"]["primary"] = [
            (a+b)/2 for a, b in zip(cell["actions"]["impulse"], cell["actions"]["dense"], strict=True)]
        tests = {}
        for mode, panel in cell["metrics"].items():
            for method, result in panel.items():
                family, bound = gate(mode, method)
                if family:
                    tests.setdefault(family, []).append(result["contrast"]["low"] > bound)
        if {k: all(v) for k, v in tests.items()} != cell["checks"]:
            raise ValueError(f"{key} checks inconsistent with lower limits")
        cell["tests"] = tests
    if all(all(c["checks"].values()) for c in cells.values()) != doc["all_checks"]:
        raise ValueError("Global verdict inconsistent with checks")
    return cells


def rows(cells):
    for key in CELLS:
        c = cells[key]
        for mode in ("primary", *MODES):
            panel = c["metrics"][mode]
            times = c["timing"][mode]
            actions = dict(zip(ACTIONS, c["actions"][mode], strict=True))
            for method in METHODS:
                item = panel[method]
                d = item["contrast"]
                family, bound = gate(mode, method)
                row = dict(cell=key, mode=mode, method=method, accuracy_pct=item["accuracy"],
                           teacher_accuracy_pct=c["teacher_accuracy"], teacher_agreement_pct=item["teacher"],
                           teacher_delta_pp=item["teacher_delta"], q=item["q"],
                           disagreement=item["disagreement"],
                           wrong_teacher_and_different=item["wrong_teacher_and_different"],
                           delta_pp=d["mean"], low_pp=d["low"], high_pp=d["high"],
                           omit_min_pp=d["omit_min"], omit_max_pp=d["omit_max"],
                           gate=family, threshold_pp=bound, passed=d["low"] > bound if family else None,
                           windows=len(times), router_action_share=actions.get(method))
                for i, value in enumerate(d["replicates"], 1):
                    row[f"delta_{i}_pp"] = value
                    row[f"selected_{i}"] = c["selected"][i-1]
                    row[f"router_bytes_{i}"] = c["bytes"][i-1]
                    row[f"fit_all_{i}_s"] = c["fit_all_s"][i-1]
                row["router_median_ms"] = median(times)
                row["router_p95_ms"] = quantiles(times, n=100, method="inclusive")[94]
                yield row


def render_csv(cells):
    buf = StringIO()
    data = list(rows(cells))
    writer = csv.DictWriter(buf, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return buf.getvalue()


def fmt(value):
    return f"{value:.2f}".replace(".", ",").replace("-", "−")


def signed(value):
    return ("+" if value > 0 else "") + fmt(value)


def table(headers, data):
    def line(items):
        return "| " + " | ".join(items) + " |"
    return "\n".join([line(headers), line(["---"]+["---:"]*(len(headers)-1)),
                      *(line(row) for row in data)])


def render_md(cells):
    checks, costs = [], []
    names = list(CELLS.values())
    panels = [cells[k]["metrics"] for k in CELLS]
    primary = [panel["primary"] for panel in panels]
    for k, label in CELLS.items():
        c = cells[k]
        d = c["metrics"]["primary"]["selected"]["contrast"]
        tests = c["tests"]
        checks.append([label, f"{signed(d['mean'])} [{fmt(d['low'])} … {fmt(d['high'])}]",
                       f"{fmt(d['omit_min'])} … {fmt(d['omit_max'])}",
                       *(f"{sum(tests[n])}/{len(tests[n])}" for n in
                         ("primary", "matched_fixed", "window", "clean", "stress"))])
        ms = [v for m in MODES for v in c["timing"][m]]
        p95 = quantiles(ms, n=100, method="inclusive")[94]
        costs.append(f"{label} {fmt(median(ms))} / {fmt(p95)}")
    accuracy = []
    for method, desc in METHODS.items():
        vals = []
        for p in primary:
            val = p[method]["accuracy"]
            best = max(item["accuracy"] for item in p.values())
            vals.append(f"**{fmt(val)}**" if val == best else fmt(val))
        accuracy.append([f"`{method}`", desc, *vals])
    modes = []
    for m, desc in MODES.items():
        vals = []
        _, bound = gate(m, "raw")
        for p in panels:
            d = p[m]["raw"]["contrast"]
            val = f"{signed(d['mean'])} / {fmt(d['low'])}"
            vals.append(f"**{val}**" if bound is not None and d["low"] <= bound else val)
        modes.append([f"`{m}`", desc, *vals])
    inverse = min(c["actions"]["impulse"][1] for c in cells.values())
    size = "{:,}".format(max(max(c["bytes"]) for c in cells.values())).replace(",", " ")
    sparse_count = sum(c["selected"].count("sparse") for c in cells.values())
    return f"""# Выбор коррекции по окну. Результаты пилота

**Общий критерий не выполнен.** Только Fashion-MNIST с Ridge прошёл сравнение с выбранной коррекцией и всеми 13 фиксированными методами. Во всех четырёх случаях простое правило по энергии двух пиков достигло такой же или более высокой средней точности, чем `router`. Везде провален хотя бы один стресс-тест.

## Критерии и неопределённость

[I — ISOLET, F — Fashion-MNIST](SOURCES.md), R — Ridge, L — логистическая регрессия. Для каждой головы пять групп по 256 или 1 024 тестовых объекта соответственно. Основной тест усредняет поровну импульсные и плотные окна на тех же объектах внутри группы. В таблицах Δ — точность `router` минус точность указанного метода в п.п. по истинным классам. Приведены парные 95%-интервалы Стьюдента по пяти группам и диапазон средних при исключении одной группы. Они описательные, без поправок. Головы используют одни объекты, дикторы могут повторяться.

{table(["Задача", "Δ к selected [95%]", "Без одной группы", "primary", "matched_fixed", "window", "clean", "stress"], checks)}

Указано число пройденных проверок из общего числа. По [локально зафиксированному протоколу](PROTOCOL.md) нижняя граница должна строго превышать +0,5 п.п. против `selected`, каждого фиксированного метода и каждого из `nearest`, `energy`, `regression`. На чистом входе порог против `raw` равен −0,3 п.п., в восьми стрессах −1 п.п. Нужны все проверки во всех ячейках. У I-L среди фиксированных методов порог не пройден против `remixed`, `sparse` и `neural`, у I-R и F-L только против `sparse`. Из оконных сравнений пройдены лишь два с `regression` на Fashion-MNIST.

## Точность на основной смеси, %

{table(["Метод", "Принцип", *names], accuracy)}

Жирным выделен максимум. Первые пять строк — действия, доступные всем семи правилам выбора. Из 512 импульсных пар для экспертов выделено 408 на обучение и 104 на настройку. Ещё 128 пар задают шесть профилей. `selected` выбирает один из 13 методов по совпадению с чистым классификатором на наблюдаемых и повёрнутых остатках. В {sparse_count} из 20 групп выбран `sparse`. У I-R выигрыш `router` по совпадению с чистым классификатором над `selected` равен {signed(primary[0]["selected"]["teacher_delta"])} п.п., по истинным классам лишь {signed(primary[0]["selected"]["contrast"]["mean"])} п.п.

`router` выбирает коррекцию по остальным 63 строкам окна. По сравнению с `single` прирост составляет {fmt(min(p["single"]["contrast"]["mean"] for p in primary))}–{fmt(max(p["single"]["contrast"]["mean"] for p in primary))} п.п. `history` и `changing` начинают с `raw`, поэтому сравнение включает цену первого окна. На I-R все решения `router`, `nearest` и `energy` совпали. На F-L расхождение классов с `energy` составило {fmt(100*primary[3]["energy"]["disagreement"])}% при Δ {signed(primary[3]["energy"]["contrast"]["mean"])} п.п. Сходство средних само по себе не доказывает эквивалентность.

## Плотность и устойчивость

В ячейках указаны Δ к `raw` и нижняя граница, п.п. **Жирный шрифт** отмечает провал порога. Первые два режима оцениваются совместно в основном тесте.

{table(["Режим", "Искажение", *names], modes)}

Для каждого заданного числа импульсов [ковариации импульсного и гауссова шумов до float16 совпадают](channels.py). В импульсном режиме `router` выбирал `inverse` минимум в {fmt(100*inverse)}% строк каждой ячейки. В плотном режиме на ISOLET преобладали `remixed` и `linear` вместе, на Fashion-MNIST выбирались `raw` и `linear`. На F-L при плотном шуме средняя точность снизилась. Для `clipped` на F-R и F-L положительное среднее скрывает широкую неопределённость. `mixture` совмещает оба шума в одной строке и отличается от основного теста.

До боковых связей ожидаемая доля координат с импульсом равна 2/26 ≈ 7,7% для ISOLET и 2/10 = 20% для Fashion-MNIST. Размерность, задача и свойства голов меняются одновременно. Проверить влияние плотности отдельно можно на новых данных, варьируя число импульсов при одной голове и фиксируя мощность. Выводы ограничены смоделированными каналами.

## Проверка и данные

Максимальный размер `router` — {size} байт при лимите 2 МиБ. [Код предсказаний](experiment.py) проверял размеры всех моделей и точное сохранение чистых оценок. Медиана / p95 времени `restore` для 64 строк составили в мс {", ".join(costs)}. Это измерения под параллельной нагрузкой без времени накопления окна.

[CSV](summary.csv) охватывает 4 × 12 × 21 сравнение. `q` и `disagreement` — доли расхождений с `router` по правильности и по классу. `wrong_teacher_and_different` считает долю всех случаев с разными классами и ошибкой чистой головы. `router_action_share` показывает частоту выбора соответствующего действия, `fit_all` — время обучения набора моделей. Номера 1–5 соответствуют группам. Пустое поле критерия означает отсутствие отдельного порога.

Команда `python -B -m regime_study.report --check` сверяет таблицы с [метриками](results/metrics.json) и [замерами](results/timing.json) без обучения и чтения меток. Для пересборки укажите `--write`. При втором полном запуске совпали следующие SHA-256. Это проверка вычислений на тех же объектах. Скрипт отчёта сверяет хеш метрик, а хеш манифеста решений приведён из записи повтора.

- `metrics.json` — `{METRICS_SHA}`
- `decisions.json` — `{DECISIONS_SHA}`
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="compare generated tables with saved files")
    action.add_argument("--write", action="store_true", help="regenerate both tables")
    args = parser.parse_args()
    cells = load()
    for file, text in [("RESULTS.md", render_md(cells)), ("summary.csv", render_csv(cells))]:
        path = BASE / file
        payload = text.encode("utf-8")
        if args.write:
            path.write_bytes(payload)
        elif not path.exists() or path.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise SystemExit(f"Missing or outdated {file}")
        print(file, "written" if args.write else "OK")


if __name__ == "__main__":
    main()
