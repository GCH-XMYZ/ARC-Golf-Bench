"""Shared candidate rules; trusted paths only, never imports a candidate."""
import ast,re,sys

_STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", ()))

def _is_stdlib_import(name):
    """True when *name*'s top-level module is Python standard library."""
    return name.split(".")[0] in _STDLIB_MODULES

_FS_API_NAMES = frozenset({
    "open", "listdir", "scandir", "walk", "glob", "iglob",
    "exists", "isfile", "isdir", "abspath", "realpath", "getcwd",
    "read_text", "read_bytes", "readlines", "readline",
})

def check_imports(filepath):
    """Check *filepath* for any import outside the Python standard library.

    Returns a list of human-readable violation strings (empty = clean).
    Any stdlib top-level module is permitted (``re``, ``math``, ``os``,
    ``itertools``, ...); third-party packages are violations.  Catches
    ``import numpy``, ``from requests import ...``, and dynamic
    workarounds such as ``__import__('pandas')``.
    """
    with open(filepath, "r", encoding="utf-8-sig") as f:
        source = f.read()

    violations = []

    # ── static import / from-import ──
    try:
        tree = ast.parse(source)
    except SyntaxError:
        violations.append("(could not parse file for import check)")
        return violations

    importlib_modules=set();importlib_functions=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            importlib_modules.update(a.asname or a.name for a in node.names if a.name=='importlib')
        elif isinstance(node,ast.ImportFrom) and node.module=='importlib':
            importlib_functions.update(a.asname or a.name for a in node.names if a.name=='import_module')
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_stdlib_import(alias.name):
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None and not _is_stdlib_import(node.module):
                violations.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call) and node.args:
            # Inspect actual call nodes, not comments/docstrings or compressed
            # source strings. Dynamic/obfuscated execution is checked at runtime.
            name=node.func.id if isinstance(node.func,ast.Name) else None
            importing=(name=='__import__' or name in importlib_functions or
                isinstance(node.func,ast.Attribute) and node.func.attr=='import_module' and
                isinstance(node.func.value,ast.Name) and node.func.value.id in importlib_modules)
            arg=node.args[0]
            if importing and isinstance(arg,ast.Constant) and isinstance(arg.value,str):
                if not _is_stdlib_import(arg.value):
                    violations.append(f'dynamic import({arg.value!r})  # import not allowed')

    return violations

def check_data_json_access(filepath):
    """Check *filepath* for any reference to the data.json task file.

    p must be a pure function: data.json contains the train/test/arc-gen
    inputs AND their expected outputs, so reading it would let a solution
    look up the answers instead of computing the transformation.

    Returns a list of violation strings (empty = clean).
    Only guards data.json access — eval/exec and other file paths are
    intentionally NOT checked, so golf solutions that use eval/exec for
    compression are unaffected (the child-side runtime guard is the
    actual enforcement; this is fast-fail feedback).
    """
    with open(filepath, "r", encoding="utf-8-sig") as f:
        source = f.read()

    violations = []

    # AST-based string-literal check — NOT a raw source-text regex: a
    # comment or docstring that merely MENTIONS data.json must not fail
    # a valid candidate.  Adjacent-literal concatenation ('dat' 'a.json')
    # is folded into a single Constant by the parser, so it is caught
    # here for free.
    _data_ref = re.compile(r"data\.json", re.IGNORECASE)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return violations  # parse errors reported by check_imports
    # String constants that ARE statements (module/class/function
    # docstrings, stray string-expression lines) are documentation, not
    # references — skip them so a docstring that merely mentions
    # data.json does not fail a valid candidate.
    _docstring_ids = {
        id(n.value) for n in ast.walk(tree)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
    }
    for node in ast.walk(tree):
        if id(node) in _docstring_ids:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Direct reference: open('data.json'), open('./data.json'),
            # os.path.join(dir, 'data.json'), '../data.json', 'DATA.JSON',
            # … (case-insensitive: the file resolves case-insensitively
            # on Windows)
            if _data_ref.search(node.value):
                violations.append(
                    "data.json  # direct reference to the task data file")
        elif isinstance(node, ast.BinOp) \
                and isinstance(node.op, ast.Add):
            # Concatenation obfuscation: 'dat' + 'a.json' or vice versa
            # (constant folding would catch plain literals; this catches
            # the explicit + form).
            if isinstance(node.left, ast.Constant) \
                    and isinstance(node.right, ast.Constant) \
                    and isinstance(node.left.value, str) \
                    and isinstance(node.right.value, str):
                _ab = (node.left.value + node.right.value).lower()
                _ba = (node.right.value + node.left.value).lower()
                if _ab == "data.json" or _ba == "data.json":
                    violations.append(
                        f"'{node.left.value}' + '{node.right.value}'  "
                        f"# concatenated 'data.json'")

    # File-system API calls — the only way to reach data.json after the
    # literal checks is by constructing its path dynamically and opening
    # it; any fs-API call in the candidate is therefore a violation.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = None
        if isinstance(f, ast.Name):
            name = f.id
        elif isinstance(f, ast.Attribute):
            # Method call on a string literal (e.g. '.'.join, .lower())
            # is not file access.  Path-building attribute calls like
            # os.path.join stay violations even though stdlib imports are
            # now allowed — the pure-function rule forbids them.
            if isinstance(f.value, ast.Constant) \
                    and isinstance(f.value.value, str):
                continue
            name = f.attr
        if name in _FS_API_NAMES:
            violations.append(
                f"{name}(...)  # file-system access is not allowed "
                f"(candidate must be a pure function)")

    return violations

def check_utf8(filepath):
    """Return an error string when *filepath* is not valid UTF-8 (None = ok).

    The benchmark requires UTF-8 candidate source — every later read
    (count_p_defs / check_imports / check_data_json_access) opens with
    ``encoding="utf-8"``, so a non-UTF-8 file (e.g. a latin-1 coding
    cookie) used to crash those checks with an uncaught
    UnicodeDecodeError and a raw traceback.  main() calls this right
    after the byte-count print so the failure is a clean, readable
    rejection.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            f.read()
    except UnicodeDecodeError as e:
        return (f"candidate is not valid UTF-8 ({e}) — "
                f"re-save the file as UTF-8 (a coding-cookie encoding "
                f"like latin-1 is not accepted)")
    return None
