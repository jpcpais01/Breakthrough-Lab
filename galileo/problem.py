"""A problem: a few equations, some placeholders, and what is asked."""
from dataclasses import dataclass, field
import sympy as sp
from sympy.core.function import AppliedUndef
from .lang import (SYM, COORDS, FUNCS, CONSTS, to_prefix, from_prefix,
                   from_prefix_eq, split, LangError)


@dataclass
class Problem:
    kind: str                 # 'solve' (law in, object out) or 'link' (objects in, law out)
    law: str                  # generator name, e.g. 'mechanics.oscillator'
    unknowns: list            # placeholders: F0(x, t) or C0
    eqs: list                 # [(lhs, rhs)]
    answer: list = None       # solve: one expression per unknown; link: [(lhs, rhs)]
    conds: list = field(default_factory=list)   # e.g. [('nonconst', 0)]

    # ------------------------------------------------------------ tokens
    def _decls(self):
        out = []
        for u in self.unknowns:
            if isinstance(u, AppliedUndef):
                out += [u.func.__name__] + [a.name for a in u.args] + [';']
            else:
                out += [u.name, ';']
        return out

    def src(self):
        out = ['SOLVE' if self.kind == 'solve' else 'LINK'] + self._decls()
        for lhs, rhs in self.eqs:
            out += ['EQ'] + to_prefix(lhs) + to_prefix(rhs)
        return out

    def tgt(self):
        if self.kind == 'link':
            lhs, rhs = self.answer[0]
            return ['EQ'] + to_prefix(lhs) + to_prefix(rhs)
        out = []
        for i, a in enumerate(self.answer):
            out += ([';'] if i else []) + to_prefix(a)
        return out

    def funcs(self):
        return {u.func.__name__: u for u in self.unknowns if isinstance(u, AppliedUndef)}

    def coords(self):
        seen = []
        for u in self.unknowns:
            for a in getattr(u, 'args', ()):
                if a not in seen:
                    seen.append(a)
        return seen

    # ------------------------------------------------- reading an answer
    def parse_answer(self, toks):
        """Tokens the model wrote -> candidate (raises LangError if malformed)."""
        if self.kind == 'link':
            return [from_prefix_eq(toks, self.funcs())]
        parts = split(toks)
        if len(parts) != len(self.unknowns):
            raise LangError('wrong number of answers')
        return [from_prefix(p) for p in parts]      # no placeholders allowed

    # ------------------------------------------------ reading a problem
    @staticmethod
    def from_src(toks, law='typed'):
        """Tokens of a source sequence -> Problem with no answer."""
        if not toks or toks[0] not in ('SOLVE', 'LINK'):
            raise LangError('a problem starts with SOLVE or LINK')
        kind = 'solve' if toks[0] == 'SOLVE' else 'link'
        i, unknowns = 1, []
        while i < len(toks) and toks[i] != 'EQ':
            j = toks.index(';', i)
            name, args = toks[i], toks[i + 1:j]
            if name in FUNCS and args and all(a in COORDS for a in args):
                unknowns.append(sp.Function(name)(*[SYM[a] for a in args]))
            elif name in CONSTS and not args:
                unknowns.append(SYM[name])
            else:
                raise LangError('bad declaration')
            i = j + 1
        funcs = {u.func.__name__: u for u in unknowns if isinstance(u, AppliedUndef)}
        eqs, body = [], toks[i:]
        starts = [k for k, t in enumerate(body) if t == 'EQ'] + [len(body)]
        for a, b in zip(starts, starts[1:]):
            eqs.append(from_prefix_eq(body[a:b], funcs))
        if not eqs or not unknowns:
            raise LangError('empty problem')
        return Problem(kind, law, unknowns, eqs)
