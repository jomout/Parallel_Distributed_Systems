import struct
import subprocess
import sys
import tempfile
from pathlib import Path


UINT32_MAX = 2**32 - 1


def pack_values(values):
    return struct.pack(f"={len(values)}I", *values)


def run_selection(launcher, path, rank):
    return subprocess.run(
        [*launcher, str(path), str(rank)],
        capture_output=True,
        text=True,
        timeout=15,
    )


def check_selection(launcher, directory, name, values, ranks):
    path = directory / f"{name} input.bin"
    path.write_bytes(pack_values(values))
    ordered = sorted(values)

    for rank in ranks:
        result = run_selection(launcher, path, rank)
        expected = f"Selected value: {ordered[rank]}"

        if result.returncode != 0 or result.stdout.splitlines().count(expected) != 1:
            raise RuntimeError(
                f"{name} (K={rank}): expected {expected!r} with exit status 0.\n"
                f"Exit status: {result.returncode}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )


def check_rejected(launcher, directory, name, data, rank, diagnostic):
    path = directory / f"{name} input.bin"
    path.write_bytes(data)
    result = run_selection(launcher, path, rank)

    if result.returncode == 0 or diagnostic not in result.stderr:
        raise RuntimeError(
            f"{name} (K={rank}): expected an error containing {diagnostic!r}.\n"
            f"Exit status: {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


def test_selection(launcher, directory):
    check_selection(
        launcher,
        directory,
        "duplicates_and_uint32_boundaries",
        values=[UINT32_MAX, 4, 0, 9, 4, 0, 20, 4],
        ranks=(0, 4, 7),
    )
    check_selection(
        launcher,
        directory,
        "single_value",
        values=[UINT32_MAX],
        ranks=(0,),
    )
    check_selection(
        launcher,
        directory,
        "all_values_equal",
        values=[7, 7, 7, 7],
        ranks=(2,),
    )


def test_input_validation(launcher, directory):
    check_rejected(
        launcher,
        directory,
        "rank_out_of_bounds",
        data=pack_values([7, 7, 7, 7]),
        rank=4,
        diagnostic="rank is outside the input",
    )
    check_rejected(
        launcher,
        directory,
        "negative_rank",
        data=pack_values([7, 7, 7, 7]),
        rank=-1,
        diagnostic="K must be a nonnegative integer",
    )
    check_rejected(
        launcher,
        directory,
        "malformed_binary_file",
        data=b"abc",
        rank=0,
        diagnostic="input size must be a multiple of four bytes",
    )
    check_rejected(
        launcher,
        directory,
        "empty_input",
        data=b"",
        rank=0,
        diagnostic="input contains no values",
    )


def main():
    launcher = sys.argv[1:]
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        test_selection(launcher, directory)
        test_input_validation(launcher, directory)


if __name__ == "__main__":
    main()
