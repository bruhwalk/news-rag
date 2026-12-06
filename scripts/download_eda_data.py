"""Download and verify the fixed raw inputs used by the EDA notebook."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == entry["sha256"]


def restore(archive, destination, snapshot, inputs):
    if not matches(archive, snapshot["archive"]):
        raise ValueError("Размер или SHA256 архива не совпадает с манифестом снимка.")
    with tempfile.TemporaryDirectory(prefix="news-rag-eda-extract-") as temporary:
        staging = Path(temporary)
        seen = set()
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                if member.isdir():
                    continue
                if not member.isfile() or member.name not in inputs or member.name in seen:
                    raise ValueError(f"Неожиданный файл в архиве: {member.name}")
                entry = inputs[member.name]
                if member.size != entry["bytes"]:
                    raise ValueError(f"Неверный размер файла: {member.name}")
                target = staging / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if not matches(target, entry):
                    raise ValueError(f"SHA256 файла не совпадает: {member.name}")
                seen.add(member.name)
        if seen != inputs.keys():
            raise ValueError(f"В архиве отсутствуют файлы: {sorted(inputs.keys() - seen)}")
        # Replace inputs only after every archived file has passed verification.
        for name in inputs:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging / name), target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Использовать уже скачанный архив")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT,
        help="Корень распаковки; по умолчанию корень проекта",
    )
    args = parser.parse_args()
    snapshot = json.loads((ROOT / "docs/reference/eda_inputs.json").read_text())
    inputs = {}
    for name in snapshot["input_manifests"]:
        for entry in json.loads((ROOT / name).read_text())["files"]:
            path = Path(entry["path"])
            if path.is_absolute() or ".." in path.parts or path.parts[:2] != ("data", "raw"):
                raise ValueError(f"Недопустимый путь в манифесте: {path}")
            if entry["path"] in inputs:
                raise ValueError(f"Повторный путь в манифестах: {path}")
            inputs[entry["path"]] = entry
    destination = args.output_dir.resolve()
    if all(matches(destination / name, entry) for name, entry in inputs.items()):
        print("Оба исходных файла уже на месте; размеры и SHA256 совпадают.")
        return
    if args.archive is not None:
        restore(args.archive.expanduser(), destination, snapshot, inputs)
    else:
        url = snapshot["archive"]["url"]
        print(f"Скачивание снимка {snapshot['snapshot_id']}: {url}", flush=True)
        with tempfile.TemporaryDirectory(prefix="news-rag-eda-download-") as temporary:
            archive = Path(temporary) / snapshot["archive"]["filename"]
            try:
                with urlopen(url, timeout=60) as response, archive.open("wb") as output:
                    shutil.copyfileobj(response, output)
            except URLError as error:
                raise ValueError(
                    f"Не удалось получить архив: {error}. Проверьте доступность релиза; "
                    "для отдельно полученного архива используйте --archive (см. eda/README.md)."
                ) from error
            restore(archive, destination, snapshot, inputs)
    print(f"Два исходных файла распакованы и проверены по SHA256: {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SystemExit(f"Ошибка подготовки EDA: {error}") from error
