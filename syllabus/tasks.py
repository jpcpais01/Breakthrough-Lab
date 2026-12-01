"""Tasks: a problem space, a canonical exam prompt, and two held-out exams.

Split is by CRC32 of the canonical prompt: 10% validation exam (used during search),
10% final exam (touched only when confirming finalists), 80% available for teaching.
"""
import random, re, string

from core import SPECIALS, stable_hash


class ArithTask:
    def __init__(self, name, op, da, db, max_len):
        self.name, self.op, self.da, self.db, self.max_len = name, op, da, db, max_len
        chars = string.digits + string.ascii_lowercase + "+-*/=<>|;:,.()[]#_^~ "
        self.vocab = SPECIALS + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self._pat = re.compile(r"(\d+)" + re.escape(op) + r"(\d+)=")
        rng = random.Random(777)
        self.val, self.final = self._exam(rng, 0), self._exam(rng, 1)

    def split(self, a, b):
        return stable_hash(f"{a}{self.op}{b}=") % 10  # 0 = val exam, 1 = final exam, else teachable

    @staticmethod
    def number(rng, max_digits):
        d = rng.randint(1, max_digits)
        return rng.randint(0 if d == 1 else 10 ** (d - 1), 10 ** d - 1)

    def draw(self, rng):
        return self.number(rng, self.da), self.number(rng, self.db)

    def sample(self, rng):
        """A teachable problem from the exam's own distribution."""
        while True:
            p = self.draw(rng)
            if self.split(*p) > 1:
                return p

    def _exam(self, rng, which):
        seen, tries = [], 0
        while len(seen) < 1000 and tries < 2_000_000:
            tries += 1
            p = self.draw(rng)
            if self.split(*p) == which and p not in seen:
                seen.append(p)
        return seen

    def prompt(self, p):
        return f"{p[0]}{self.op}{p[1]}="

    def answer(self, p):
        return str(p[0] + p[1] if self.op == "+" else p[0] * p[1])

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def leaks(self, prompt, target):
        return any(self.split(int(a), int(b)) <= 1 for a, b in self._pat.findall(prompt + target))


class MixTask:
    """Two arithmetic skills in one student. The exam is half addition, half multiplication."""

    def __init__(self, add, mul):
        self.name, self.add, self.mul = "addmul", add, mul
        self.vocab, self.stoi, self.max_len = mul.vocab, mul.stoi, mul.max_len
        self.val = [x for pair in zip(add.val[:500], mul.val[:500]) for x in (("+",) + pair[0], ("*",) + pair[1])]
        self.final = [x for pair in zip(add.final[:500], mul.final[:500]) for x in (("+",) + pair[0], ("*",) + pair[1])]

    def sub(self, p):
        return self.add if p[0] == "+" else self.mul

    def prompt(self, p):
        return self.sub(p).prompt(p[1:])

    def answer(self, p):
        return self.sub(p).answer(p[1:])

    def encode(self, s):
        return self.mul.encode(s)

    def decode(self, ids):
        return self.mul.decode(ids)

    def leaks(self, prompt, target):
        return self.add.leaks(prompt, target) or self.mul.leaks(prompt, target)


class JointTask:
    """Two word-level worlds in one student, as two chapters of one library. The exam mixes both."""

    def __init__(self, a, b):
        self.name, self.parts = a.name + "+" + b.name, (a, b)
        self.vocab = list(dict.fromkeys(a.vocab + b.vocab))
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        self.max_len = max(a.max_len, b.max_len)
        rng = random.Random(99)
        self.val = [(0, q) for q in a.val] + [(1, q) for q in b.val]
        self.final = [(0, q) for q in a.final] + [(1, q) for q in b.final]
        rng.shuffle(self.val), rng.shuffle(self.final)

    def prompt(self, p):
        return self.parts[p[0]].prompt(p[1])

    def answer(self, p):
        return self.parts[p[0]].answer(p[1])

    def encode(self, s):
        return [self.stoi[w] for w in s.split()]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)

    def leaks(self, prompt, target):
        return self.parts[0].leaks(prompt, target) or self.parts[1].leaks(prompt, target)


_cache = {}


def get(name):
    if name not in _cache:
        if name == "add":
            _cache[name] = ArithTask("add", "+", 3, 3, 80)
        elif name == "add5":
            _cache[name] = ArithTask("add5", "+", 5, 5, 80)
        elif name == "mul":
            _cache[name] = ArithTask("mul", "*", 3, 2, 160)
        elif name == "addmul":
            _cache[name] = MixTask(get("add"), get("mul"))
        elif name == "taxo":
            import world2
            _cache[name] = world2.TaxoTask()
        elif name == "world":
            import world
            _cache[name] = world.WorldTask()
        elif name in ("world4", "world16"):  # the same world with 4 or 16 times as many people, towns and regions
            import world
            _cache[name] = world.WorldTask(scale=int(name[5:]))
            _cache[name].name = name
        elif name == "world+taxo":
            _cache[name] = JointTask(get("world"), get("taxo"))
        elif name == "worldnl":
            import worldnl
            _cache[name] = worldnl.WorldNL()
        else:
            raise KeyError(name)
    return _cache[name]
