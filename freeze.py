"""Freeze a split's labels before any judge run on it.

  python freeze.py dev     # once: records the hash of data/labels.xlsx (the 50 tuned-on items)
  python freeze.py test    # after labelling data/test_labels.xlsx: checks it, then records hashes
  python freeze.py test_adjudication   # after the key check: freezes data/test_adjudication.csv
  python freeze.py status  # show what is frozen and whether anything changed
"""
import sys

from judge import frozen

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "status"
    force = "--force" in sys.argv
    if arg == "status":
        for split in frozen.SPLITS:
            try:
                e = frozen.check(split)
                print(f"{split}: frozen {e['frozen_at']}, unchanged")
            except RuntimeError as err:
                print(f"{split}: {err}")
    elif arg in frozen.SPLITS:
        e = frozen.freeze(arg, force=force)
        print(f"froze {arg} at {e['frozen_at']}:")
        for f, h in e["files"].items():
            print(f"  {h[:12]}  {f}")
    else:
        raise SystemExit(__doc__)
