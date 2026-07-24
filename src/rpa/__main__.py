"""Allow ``python -m rpa ...`` in addition to the installed ``rpa`` entry point."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
