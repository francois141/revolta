import os
import sys
from pathlib import Path

import revolta

HERE = Path(__file__).resolve().parent
SPEC = HERE / "add.rvspec"

if sys.stdout.isatty() and not os.getenv("NO_COLOR") and os.getenv("TERM") != "dumb":
    CYAN = "\033[1;36m"
    GREEN = "\033[1;32m"
    YELLOW = "\033[1;33m"
    RESET = "\033[0m"
else:
    CYAN = GREEN = YELLOW = RESET = ""


def section(title, color):
    heading = f"── {title} ".ljust(73, "─")
    print(f"\n{color}{heading}{RESET}\n")


def launch(n):
    return {
        "block": n,
        "arrays": [
            {"name": "a", "kind": "in", "dtype": "f32", "shape": [n]},
            {"name": "b", "kind": "in", "dtype": "f32", "shape": [n]},
            {"name": "out", "kind": "out", "dtype": "f32", "shape": [n]},
        ],
        "params": [{"ptr": "a"}, {"ptr": "b"}, {"ptr": "out"}],
    }


def verify(kernel, n):
    path = HERE / kernel
    config = None if path.suffix == ".py" else launch(n)
    return revolta.verify_kernel(path, spec=str(SPEC), config=config, dims={"N": n})


def first_output(result):
    array, elements = result.outputs[0]
    index, expression = elements[0]
    return f"{array}[{index}] = {expression}"


def show_verified(kernel, n):
    result = verify(kernel, n)
    if result.race_verdict != "PASS" or result.spec_verdict != "EQUIVALENT":
        raise AssertionError(f"Unexpected verdict for {kernel}: {result}")

    print(
        f"{kernel:<9}{result.isa:<18}{n:>3}  "
        f"{GREEN}{result.race_verdict:<7}{result.spec_verdict:<12}{RESET}"
        f"{first_output(result)}"
    )


def show_rejection(kernel, error_type, reason):
    try:
        verify(kernel, 128)
    except error_type as error:
        if reason not in str(error):
            raise
        print(f"{YELLOW}{kernel}{RESET}  ·  {error_type.__name__}")
        print(error)
    else:
        raise AssertionError(f"Revolta unexpectedly accepted {kernel}")


if __name__ == "__main__":
    print(f"{CYAN}Revolta{RESET}  ·  Vector addition")

    section(f"Specification ({SPEC.name})", CYAN)
    print(SPEC.read_text().strip())

    section("Correct results", GREEN)
    print("Kernel   Target              N  Races  Spec        First output")
    print("───────  ────────────────  ───  ─────  ──────────  ──────────────────────")
    show_verified("add.ptx", 128)
    show_verified("add.s", 64)
    show_verified("add.py", 256)

    section("Expected errors", YELLOW)
    show_rejection("add_wrong.ptx", revolta.EquivalenceError, "refuted")
    wrong = revolta.verify_race(HERE / "add_wrong.ptx", launch(128))
    print(first_output(wrong), end="\n\n")

    show_rejection(
        "add_race.ptx", revolta.GraphCheckError, "write-write race on global"
    )

    print("\n" + "─" * 73)
    print(f"{GREEN}3 verified{RESET}  ·  {YELLOW}2 rejected as expected{RESET}")
