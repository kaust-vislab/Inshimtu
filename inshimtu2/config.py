"""The C++ version's configuration files: JSON, with its options under other names."""
import json

# key -> its option, and what it holds
KEYS = {
    "input.initial_files": ("initial", list),
    "input.watch.directory_path": ("watch", str),
    "input.watch.files_regex": ("files", str),
    "input.output_ready_signal.match_regex": ("signal_regex", str),
    "input.output_ready_signal.replace_formatstr": ("signal_form", str),
    "pipeline.scripts": ("scripts", list),
    "pipeline.variables": ("variables", list),
    "control.catalyst_lib": ("catalyst_lib", str),
    "control.done_watchfile": ("done", str),
    "control.initial_connection_wait_secs": ("pause", float),
}
SECTIONS = ("input", "input.watch", "input.output_ready_signal", "pipeline", "control")
LATER = ("pipeline.commands", "pipelines", "control.delete_processed_input_files")
# (there is one process so far: which of them read the files does not matter)
NO_EFFECT = ("control.catalyst_inporter_nodes",)


def load(path):
    """({option: value}, [remarks]) of the file. ValueError, with what is wrong in it."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            content = json.load(f, object_pairs_hook=_object)
    except OSError as e:
        raise ValueError(f"cannot read {path}: {e.strerror}") from e
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
        raise ValueError(f"{path} is not JSON: {e}") from e
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    if not isinstance(content, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    options, remarks = {}, []
    for key, value in _keys(content, path):
        if _empty(value) or key in NO_EFFECT:
            continue                          # (as if it was not there)
        if key == LATER[-1] and str(value).lower() in ("false", "0"):
            continue
        if key in LATER:
            raise ValueError(f"{path}: {key} is not supported yet")
        if key not in KEYS:
            remarks.append(f"{path}: {key} is not known, so it has no effect")
            continue
        option, kind = KEYS[key]
        try:
            options[option] = _value(value, kind)
        except (TypeError, ValueError, OverflowError):
            what = {list: "a list of texts", str: "a text", float: "a number"}[kind]
            raise ValueError(f"{path}: {key} must be {what}") from None
    return options, remarks


def _object(pairs):
    """Not the last value of a key that is there twice: the C++ version took the first one."""
    names = [name for name, _ in pairs if not name.startswith("IGNORE:")]
    twice = {name for name in names if names.count(name) > 1}
    if twice:
        raise ValueError(f"{', '.join(sorted(twice))} is there twice")
    return dict(pairs)


def _keys(content, path, above=""):
    """(key, value) of all keys, those in a section as input.watch.files_regex."""
    for name, value in content.items():
        key = above + name.replace(".", r"\.")
        if name.startswith("IGNORE:"):        # (how the C++ version's examples switch a key off)
            continue
        if key not in SECTIONS or _empty(value):
            yield key, value
        elif isinstance(value, dict):
            yield from _keys(value, path, key + ".")
        else:
            raise ValueError(f"{path}: {key} must be an object, {{...}}")


def _empty(value):
    return value is None or value in ("", [], {})


def _value(value, kind):
    if kind is float:
        if isinstance(value, bool):
            raise TypeError
        return float(value)                   # ("10", too, as in the C++ version)
    for text in value if kind is list and isinstance(value, list) else [value]:
        # (a file name can hold neither a null character nor half a character)
        if not isinstance(text, str) or not text or "\0" in text or not _encodes(text):
            raise TypeError
    if not isinstance(value, kind):
        raise TypeError
    return value


def _encodes(text):
    try:
        return bool(text.encode())
    except UnicodeEncodeError:
        return False
