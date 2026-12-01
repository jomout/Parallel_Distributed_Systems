import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    launcher = sys.argv[1:]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input data.bin"

        def run(*args):
            return subprocess.run(
                [*launcher, *map(str, args)], capture_output=True, text=True, timeout=15
            )

        def check_values(values, ranks):
            path.write_bytes(struct.pack(f"={len(values)}I", *values))
            ordered = sorted(values)
            for rank in ranks:
                result = run(path, rank)
                expected = f"Selected value: {ordered[rank]}"
                if result.returncode or result.stdout.splitlines().count(expected) != 1:
                    raise RuntimeError(f"Expected {expected!r}, got {result}")

        def check_error(rank, diagnostic):
            result = run(path, rank)
            if result.returncode == 0 or diagnostic not in result.stderr:
                raise RuntimeError(f"Expected {diagnostic!r}, got {result}")

        maximum = 2**32 - 1
        check_values([maximum, 4, 0, 9, 4, 0, 20, 4], (0, 4, 7))
        check_values([maximum], (0,))
        check_values([7, 7, 7, 7], (2,))
        check_error(4, "rank is outside the input")
        check_error(-1, "K must be a nonnegative integer")
        path.write_bytes(b"abc")
        check_error(0, "input size must be a multiple of four bytes")
        path.write_bytes(b"")
        check_error(0, "input contains no values")


if __name__ == "__main__":
    main()
