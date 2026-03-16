from __future__ import annotations

import shutil
from pathlib import Path


def unique_destination_path(destination: Path, source_folder_name: str) -> Path:
    if not destination.exists():
        return destination

    stem = destination.stem
    suffix = destination.suffix
    parent = destination.parent
    counter = 1

    while True:
        candidate = parent / f"{stem}__from_{source_folder_name}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def merge_folder_into_target(source_folder: Path, target_folder: Path) -> None:
    if not source_folder.exists():
        print(f"SKIP: Source folder not found: {source_folder}")
        return

    if not target_folder.exists():
        target_folder.mkdir(parents=True, exist_ok=True)

    for file_path in source_folder.rglob("*"):
        if not file_path.is_file():
            continue

        relative_path = file_path.relative_to(source_folder)
        target_file = target_folder / relative_path
        target_file.parent.mkdir(parents=True, exist_ok=True)
        safe_target = unique_destination_path(target_file, source_folder.name)

        shutil.move(str(file_path), str(safe_target))
        if safe_target != target_file:
            print(f"RENAMED: {file_path.name} -> {safe_target.name}")
        else:
            print(f"MOVED: {file_path.name}")

    # Remove leftover empty directories, then remove source folder if empty.
    for directory in sorted(source_folder.rglob("*"), reverse=True):
        if directory.is_dir():
            try:
                directory.rmdir()
            except OSError:
                pass

    try:
        source_folder.rmdir()
        print(f"REMOVED EMPTY SOURCE: {source_folder}")
    except OSError:
        print(f"NOTICE: Source still has content and was not removed: {source_folder}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent

    merge_jobs = [
        ("fruits2", "fruits"),
        ("leaves2", "leaves"),
    ]

    for source_name, target_name in merge_jobs:
        source_folder = base_dir / source_name
        target_folder = base_dir / target_name
        print(f"\nMerging '{source_name}' into '{target_name}'...")
        merge_folder_into_target(source_folder, target_folder)

    print("\nDone.")


if __name__ == "__main__":
    main()
