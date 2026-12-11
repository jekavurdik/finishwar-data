#!/usr/bin/env python3
"""Переводы данных сайта: data/tr/<lang>.json — словарь {"русская строка": "перевод"}.

Команды:
  missing --data ../data --src war_forecast.py [--out missing.json]
      найти русские строки из data/inputs.json, data/forecast.json и
      war_forecast.py, для которых нет перевода (по каждому языку).
  merge --data ../data --lang en --file new_en.json
      добавить переводы из файла {"русская строка": "перевод"}.
  prune --data ../data --src war_forecast.py
      удалить переводы строк, которых больше нет ни в данных, ни в модели.
"""
import argparse
import ast
import json
import os
import re
import sys

LANGS = ["uk", "en", "pl", "de", "nl", "fr", "es"]
SKIP_KEYS = {"url", "date", "month", "key", "type", "side", "dir", "time", "updated",
             "asof", "war_start", "start", "id", "generated_at"}
CYR = re.compile(r"[А-Яа-яЁё]")


def _walk(o, out, key=None):
    if isinstance(o, dict):
        for k, v in o.items():
            if k not in SKIP_KEYS:
                _walk(v, out, k)
    elif isinstance(o, list):
        for v in o:
            _walk(v, out, key)
    elif isinstance(o, str) and CYR.search(o):
        out.add(o.strip())


def source_strings(src):
    """Русские строковые константы модели (без докстрингов и шаблонов с {})."""
    out = set()
    if not src or not os.path.exists(src):
        return out
    tree = ast.parse(open(src, encoding="utf-8").read())
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            d = ast.get_docstring(node, clean=False)
            if d:
                docs.add(d)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if CYR.search(s) and s not in docs and "{" not in s and "%" not in s:
                out.add(s.strip())
    return out


def needed(data, src):
    out = set()
    for fn in ("inputs.json", "forecast.json"):
        p = os.path.join(data, fn)
        if os.path.exists(p):
            _walk(json.load(open(p, encoding="utf-8")), out)
    out |= source_strings(src)
    return out


def tr_path(data, lang):
    return os.path.join(data, "tr", lang + ".json")


def load_tr(data, lang):
    p = tr_path(data, lang)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def save_tr(data, lang, d):
    os.makedirs(os.path.join(data, "tr"), exist_ok=True)
    with open(tr_path(data, lang), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["missing", "merge", "prune"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--file", default=None)
    a = ap.parse_args()

    if a.cmd == "missing":
        need = needed(a.data, a.src)
        res = {}
        for lang in LANGS:
            tr = load_tr(a.data, lang)
            res[lang] = sorted(s for s in need if not tr.get(s))
            print("%s: %d" % (lang, len(res[lang])))
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=1)
    elif a.cmd == "merge":
        if a.lang not in LANGS or not a.file:
            sys.exit("нужны --lang (%s) и --file" % ",".join(LANGS))
        new = json.load(open(a.file, encoding="utf-8"))
        tr = load_tr(a.data, a.lang)
        n = 0
        for k, v in new.items():
            if isinstance(v, str) and v.strip():
                tr[k.strip()] = v.strip()
                n += 1
        save_tr(a.data, a.lang, tr)
        print("%s: добавлено %d, всего %d" % (a.lang, n, len(tr)))
    elif a.cmd == "prune":
        need = needed(a.data, a.src)
        for lang in LANGS:
            tr = load_tr(a.data, lang)
            kept = {k: v for k, v in tr.items() if k in need}
            save_tr(a.data, lang, kept)
            print("%s: удалено %d, осталось %d" % (lang, len(tr) - len(kept), len(kept)))


if __name__ == "__main__":
    main()
