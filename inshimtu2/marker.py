"""Markers: the files with which a simulation says that another one is whole."""
import functools
import os
import re
import string

from .watch import Item, identity, in_order, match


@functools.lru_cache(maxsize=1000)
def _real(directory):
    return os.path.realpath(directory)


def _beside(path, item):
    """The path as the listing of the directory with ``item`` gives it, if it leads there."""
    (where, name), listed = os.path.split(path), os.path.dirname(item)
    return os.path.join(listed, name) if where != listed and _real(where) == _real(listed) else path


class Template:
    """The marker's path comes from that of the file: "{path}.done", "{dir}/{stem}.ok", "{dir}/done.{step:04d}"."""

    none = "its name gives no marker other than the file itself"

    def __init__(self, text, warn=lambda message: None):
        """ValueError if the text is no such pattern."""
        self.text, self.directory = text, os.getcwd()        # (a script may change that)
        self._warn, self._warned = warn, False
        try:
            fields = [field for field in string.Formatter().parse(text) if field[1] is not None]
        except ValueError:
            fields = [None]
        for field in fields:
            _, name, form, how = field or (None,) * 4
            if name not in ("path", "dir", "stem", "step") or how or form and not (
                    name == "step" and re.fullmatch(r"0?\d{0,2}d?", form, re.A)):
                raise ValueError(f"{text!r} is no such pattern; there are {{path}}, {{dir}}, {{stem}} (the name "
                                 "without its suffix) and {step}, also as {step:04d}")
        self.needs_step = any(name == "step" for _, name, *_ in fields)
        one, other = (self._of(f"/d/{n}.x", n) for n in (1, 2))  # (two files of one directory)
        if one in (other, "/d/1.x"):
            raise ValueError(f"{text!r} has to give each file a marker of its own: "
                             "with {path}, {stem} or {step}, such as {path}.done")

    def bare(self, directory):
        """Whether a marker's name may be that of a file, too."""
        return self._of(os.path.join(directory, "1.x.y"), 1) == os.path.join(directory, "1.x")

    def _of(self, path, step):
        directory, name = os.path.split(path)
        named = self.text.format(path=path, dir=directory, stem=os.path.splitext(name)[0], step=step)
        return _beside(os.path.join(self.directory, named), path)

    def split(self, items, pattern):
        """The files among the Items, without the markers that are in the directory, too;
        and path -> the paths of its markers: one (none: it cannot be told yet)."""
        _real.cache_clear()                   # (a link may have been moved since the last look)
        of, steps = {}, {}
        for i in items:
            marker = None if self.needs_step and i.step is None else self._of(i.path, i.step)
            of[i.path] = () if marker in (None, i.path) else (marker,)
            step = i.step if i.named else i.path                   # (each without a step gets a number of its own)
            if of[i.path] and steps.setdefault(marker, step) != step and not self._warned:
                self._warned = True           # (each time that it is written all of them are processed again)
                self._warn(f"--marker: {marker} is the marker of more than one file or step ({{stem}} is the name "
                           "without all that follows its last dot)")
        markers = {m for its in of.values() for m in its}
        return [i for i in items if i.path not in markers], of

    def item(self, path, markers, pattern):
        return match(path, pattern)


class Signals:
    """The C++ version's input.output_ready_signal: a file in the directory whose path matches ``regex``
    is the marker of the file whose path ``form`` makes of that. That one may be anywhere, and have more than one."""
    none = "it has no marker yet (which has to match --files)"

    def __init__(self, regex, form):
        self.regex, self.form, self.directory = regex, _form(form, regex.groups), os.getcwd()
        self.given = ()                       # the files that the Watch was given
        self._for = {}                        # path of a signal of one of them -> its identity as that

    def bare(self, directory):
        """As in Template: what the regex matches is a signal, always."""
        return False

    def file(self, path):
        """The file whose signal this is; None: it is no signal; "": it is one, but not for any file now."""
        named = "".join(self.form(m) for m in self.regex.finditer(path))
        if not named:
            return None
        found = _beside(os.path.join(self.directory, named), path)
        if found == path:
            return None
        # (one that was given: by the path that the Watch knows. Not the others: a link may be moved later.
        # As long as nothing is at the new place, a signal that has not changed is that of the file before)
        if self.given:
            where, name = os.path.split(found)
            known = os.path.join(_real(where), name)
            if known in self.given:
                self._for[path] = identity(path)
                return known
            if path in self._for and not os.path.lexists(found) and identity(path) == self._for[path]:
                return ""
        return found

    def split(self, items, pattern):
        _real.cache_clear()                   # (a link may have been moved since the last look)
        of, signals = {}, set()
        for i in items:
            path = self.file(i.path)
            if path is not None:              # (it may have a signal, too: it is no file for that)
                signals.add(i.path)
            if path != "":
                of.setdefault(path or i.path, []).extend([i.path] if path else [])
        return [self.item(path, its, pattern) for path, its in of.items() if path not in signals], {
            path: tuple(sorted(its)) for path, its in of.items()}

    def item(self, path, signals, pattern):
        """The file's Item. If its name has no step, that of the last of these signals counts."""
        item = match(path, pattern) or Item(path)
        its = in_order(filter(None, (match(s, pattern) for s in signals)))
        if its and not item.named:
            by = ([i for i in its if i.named] or its[:1])[-1]
            item = Item(path, by.step, by.time if item.time is None else item.time)
        return item


def _form(text, groups):
    """What Boost's regex_replace puts in the place of a match, as a function of that."""
    parts = []
    for m in re.finditer(r"\$(?:\$|(?P<all>&)|(?P<n>\d+)|\{(?P<in>\d+)\})|\\(?P<b>[1-9])|\\(?P<c>\W)|[^\\$]+|.",
                         text, re.S):
        number = 0 if m["all"] else next((int(m[g]) for g in ("n", "in", "b") if m[g]), None)
        if number is None and m[0] in ("$", "\\"):
            raise ValueError(f"{text!r}: only $1 (or ${{1}}, \\1), $& and $$ are supported")
        if number is None:
            parts.append(m["c"] or m[0].replace("$$", "$"))
        elif number <= groups:                # (else it is nothing, as in Boost)
            parts.append(number)
    return lambda match: "".join(p if isinstance(p, str) else match[p] or "" for p in parts)
