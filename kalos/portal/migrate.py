from kalos._moved import alias
from kalos.storage.migrate import main

if __name__ == "__main__":
    raise SystemExit(main())
else:
    alias(__name__)
