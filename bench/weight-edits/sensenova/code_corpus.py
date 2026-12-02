"""Build teacher-forced examples from standard-library implementations, not benchmark solutions."""
import argparse
import contextlib
import difflib
import fnmatch
import functools
import heapq
import inspect
import json
from pathlib import Path
import random
import statistics
import string
import textwrap
import urllib.parse

FUNCTIONS = (heapq.nsmallest, difflib.get_close_matches, textwrap.dedent, inspect.cleandoc,
             urllib.parse.unquote, statistics.median_grouped, random.Random.sample, fnmatch.translate,
             contextlib.ExitStack.__exit__, functools.update_wrapper, string.capwords, textwrap.indent,
             statistics.multimode, contextlib.ExitStack.pop_all, urllib.parse.urlencode, heapq.merge)


def examples():
    import ast
    rows=[]
    for f in FUNCTIONS:
        source=textwrap.dedent(inspect.getsource(f))
        tree=ast.parse(source).body[0]
        if ast.get_docstring(tree): tree.body.pop(0)
        rows.append([f'Implement {f.__module__}.{f.__qualname__} in Python. {inspect.getdoc(f).splitlines()[0]}',
                     '```python\n'+ast.unparse(tree)+'\n```'])
    return rows


if __name__=='__main__':
    args=argparse.ArgumentParser(); args.add_argument('out',type=Path); path=args.parse_args().out
    rows = examples()
    with path.open('x') as f: json.dump(rows,f)
