"""Run the Investor loan-default pipeline."""

import sys

from ml.investor.run import main, run

__all__ = ["run"]


if __name__ == "__main__":
    if any(arg.split("=", 1)[0] in ("--csv", "--jobs") for arg in sys.argv[1:]):
        from ml.run_german import main as german_main

        german_main()
    else:
        main()
