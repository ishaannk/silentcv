# Program templates

Each folder is a complete program that runs. `diagnose/generate.py` turns it into many instances.

- `code  #@ family => other code` marks a place for a bug. For that family the line is replaced. In
  all other instances only the marker is removed. A line can have several markers.
- `PICK(a, b, c)` becomes one of the values.
- `#? text` is a harmless comment that some instances keep.
- `meta.json` holds the kind of data, the name of the group column, and words that may be renamed.
