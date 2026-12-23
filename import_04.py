"""Import the embedded video and cut list of a LazyCut 0.4 project.

The legacy envelope is a little-endian uint32, that many bytes of UTF-8
JSON, then the video bytes in files[] order. No original path is opened.
"""
import argparse
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys

SIZES = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720)}
MAX_HEADER = 8 * 1024**2
MAX_MEDIA = 8 * 1024**3
MAX_FRAMES = 30 * 3600 * 24
WARNING = (
    "Частичный импорт 0.4. Перенесены исходники, монтажные границы, "
    "постоянная скорость, громкость и названия клипов. Рисунки, титры, "
    "эффекты, движение камеры, стоп-кадры и изменения скорости сохранены "
    "в legacy-04.json. Длительность и вид монтажа могут отличаться. "
    "Видеоданные не декодировались."
)


def require(condition, what):
    if not condition:
        raise ValueError(what)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Повторяющийся ключ JSON")
    return obj


def finite(value):
    x = float(value)
    require(math.isfinite(x), "Число вне допустимого диапазона")
    return x


def integer(x, lo=0, hi=2**53 - 1):
    require(type(x) is int and lo <= x <= hi, "Некорректный номер, кадр или размер")
    return x


def number(x, lo, hi):
    require(type(x) in (int, float) and lo <= x <= hi, "Неверная скорость или громкость")
    return float(x)


def suffix(prefix):
    # This only identifies the outer container. Never invoke a decoder on import.
    if prefix.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if len(prefix) >= 12 and prefix[4:8] == b"ftyp":
        return ".mov" if prefix[8:12] == b"qt  " else ".mp4"
    raise ValueError("Ожидается встроенное видео WebM, MP4 или MOV")


def parse(src):
    info = os.fstat(src.fileno())
    require(stat.S_ISREG(info.st_mode), "Нужен обычный файл проекта")
    prefix = src.read(4)
    require(len(prefix) == 4, "Нет заголовка проекта")
    size = integer(struct.unpack("<I", prefix)[0], 2, MAX_HEADER)
    payload = integer(info.st_size - size - 4, 1, MAX_MEDIA)
    raw = src.read(size)
    meta = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                      parse_float=finite, parse_constant=finite)
    require(isinstance(meta, dict) and meta.get("format") == "LazyCut1", "Нужен проект LazyCut1")
    files, project = meta.get("files"), meta.get("P")
    require(isinstance(files, list) and 1 <= len(files) <= 512, "Неверный список исходников")
    require(isinstance(project, dict), "Отсутствуют параметры монтажа")
    clips = project.get("clips")
    require(isinstance(clips, list) and 1 <= len(clips) <= 4096, "Неверный список клипов")
    ratio = project.get("ratio")
    require(isinstance(ratio, str) and ratio in SIZES, "Неизвестное соотношение сторон")
    width, height = SIZES[ratio]
    mute = project.get("mute", False)
    require(type(mute) is bool, "Неверный режим звука")

    sources, at = {}, 4 + size
    for index, item in enumerate(files, 1):
        require(isinstance(item, dict), "Нет описания источника")
        key = integer(item.get("id"))
        require(key not in sources, "Повторяющийся идентификатор исходника")
        count = integer(item.get("size"), 1, payload)
        require(at + count <= info.st_size, "Исходник обрезан")
        src.seek(at)
        ext = suffix(src.read(min(count, 12)))
        sources[key] = (f"source{index:02d}{ext}", at, count)
        at += count
    require(at == info.st_size, "Лишние данные после видео")

    cuts = []
    total = 0
    for c in clips:
        require(isinstance(c, dict), "Неверный клип")
        key = integer(c.get("id"))
        require(key in sources, "Клип ссылается на отсутствующее видео")
        start = integer(c.get("a"), 0, MAX_FRAMES - 1)
        end = integer(c.get("b"), start + 1, MAX_FRAMES)
        speed = number(c.get("speed", 1), .25, 4)
        volume = number(c.get("volume", 100), 0, 200)
        title = c.get("title", "")
        require(isinstance(title, str) and len(title) <= 256 and
                all(ch.isprintable() for ch in title), "Некорректное название клипа")
        total += math.ceil((end - start) / speed)
        require(total <= MAX_FRAMES, "Слишком длинный монтаж")
        cuts.append(dict(src=sources[key][0], start=start, end=end, speed=speed,
                         gain=0.0 if mute else volume / 100, title=title))
    return raw, sources.values(), dict(version=1, fps=30, width=width, height=height, clips=cuts)


def import_project(source, dest):
    source, dest = Path(source), Path(dest)
    require(source.is_file(), "Нужен обычный файл проекта")
    with source.open("rb") as src:
        raw, sources, project = parse(src)
        # The directory itself must be new, even if it would be empty.
        dest.mkdir(mode=0o700)
        created = []

        def create(name):
            path = dest / name
            file = path.open("xb")
            created.append(path)
            return file

        try:
            for name, offset, count in sources:
                src.seek(offset)
                with create(name) as target:
                    while count:
                        data = src.read(min(count, 1024**2))
                        require(data, "Видео обрезано при извлечении")
                        target.write(data)
                        count -= len(data)
            with create("legacy-04.json") as out:
                out.write(raw)
            with create("project.json") as out:
                out.write((json.dumps(project, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            dest.rmdir()
            raise
    return dest / "project.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Частичный импорт проекта LazyCut 0.4")
    parser.add_argument("source", type=Path, metavar="film.lazycut")
    parser.add_argument("dest", type=Path, metavar="NewFolder", help="Новая папка рядом с существующими")
    args = parser.parse_args(argv)
    try:
        result = import_project(args.source, args.dest)
    except FileExistsError:
        parser.error("Папка уже существует. Выберите новое имя.")
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(f"Импорт остановлен. {exc}")
    print(WARNING, file=sys.stderr)
    print(result)


if __name__ == "__main__":
    main()
