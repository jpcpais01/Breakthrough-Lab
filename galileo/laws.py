"""Physics laws as problem generators (SOLVE: law in, object out).

No generator needs a solver. Each one works backwards: draw the answer
first (a random function), push it through the law, which only takes
differentiation, and hand the model the law with the result filled in. The
model has to go the hard way round. Lample and Charton used this trick for
integrals in 2019; here it is used for every law we can write down.

The law itself is in the prompt, written out as equations, so a law the
model never trained on can still be posed to it. That is what the held-out
test measures.

Units: laws are written in natural units (the usual constants set to 1 where
that is conventional), with named parameters such as m, w, c kept symbolic.
"""
import sympy as sp
from .lang import SYM, COORDS, PARAMS, fn, cn, LangError
from .problem import Problem
from .sample import rand_expr, rand_const, ok, tidy, expand
from .check import plug

x, y, z, t, r, T, V, be = (SYM[n] for n in COORDS)
a, b, c, g, h, k, m, q, w, A, E, G, L, nu = (SYM[n] for n in PARAMS)
pi = sp.pi

MAX_SRC, MAX_TGT = 200, 48      # token limits; longer problems are redrawn


def D(e, v, n=1):
    """An unevaluated derivative: the checker (or the model) carries it out."""
    return sp.Derivative(e, (v, n))


class Scene:
    """What a generator writes into: unknowns, their true values, equations."""

    def __init__(self, rng):
        self.rng = rng
        self.unknowns, self.truth, self.eqs, self.conds = [], [], [], []

    def expr(self, *coords, **kw):
        return rand_expr(self.rng, coords, **kw)

    def unknown(self, *coords, truth=None, **kw):
        """A new unknown function with a (random, unless given) true value."""
        u = fn(sum(1 for v in self.unknowns if not v.is_Symbol), *coords)
        self.unknowns.append(u)
        if truth is None:
            truth = self.expr(*coords, **kw)
        else:                              # computed, not drawn: tidy it up
            truth = tidy(truth)
            if not truth.free_symbols & set(coords):
                raise LangError('answer does not vary')
        self.truth.append(truth)
        return u

    def constant(self, truth):
        u = cn(sum(1 for v in self.unknowns if v.is_Symbol))
        self.unknowns.append(u)
        self.truth.append(truth)
        return u

    def ev(self, template):
        """The template with every unknown replaced by its true value."""
        return plug(template, self.unknowns, self.truth)

    def eq(self, lhs, rhs):
        self.eqs.append((lhs, rhs))

    def back(self, template, tidy=None):   # noqa: the argument shadows sample.tidy on purpose
        """`template = (its true value)`: the backward step."""
        value = self.ev(template)
        if value == 0:                     # a source-free law has many answers
            raise LangError('nothing given')
        self.eq(template, tidy(value) if tidy else value)

    def start(self, u, v, n, at=0):
        """Starting conditions: the value of u and its first n-1 derivatives at v = at."""
        for i in range(n):
            lhs = sp.Subs(D(u, v, i) if i else u, v, at)
            val = self.ev(lhs)
            if not ok(val, 24):
                raise LangError('no finite starting value')
            self.eq(lhs, val)

    def answer(self, u, value):
        self.truth[self.unknowns.index(u)] = value


LAWS = {}


def law(domain):
    def deco(f):
        LAWS['%s.%s' % (domain, f.__name__)] = f
        return f
    return deco


# ---------------------------------------------------------------- mechanics
@law('mechanics')
def newton(S):
    """m x'' = F(t), from rest position and velocity."""
    X = S.unknown(t)
    S.back(m * D(X, t, 2))
    S.start(X, t, 2)


@law('mechanics')
def impulse(S):
    """p' = F(t)."""
    P = S.unknown(t)
    S.back(D(P, t))
    S.start(P, t, 1)


@law('mechanics')
def oscillator(S):
    """Driven oscillator: x'' + w^2 x = f(t)."""
    X = S.unknown(t)
    S.back(D(X, t, 2) + w**2 * X)
    S.start(X, t, 2)


@law('mechanics')
def drag(S):
    """Motion with friction: x'' + 2b x' = f(t)."""
    X = S.unknown(t)
    S.back(D(X, t, 2) + 2 * b * D(X, t))
    S.start(X, t, 2)


@law('mechanics')
def damped_oscillator(S):
    """Damped driven oscillator: x'' + 2b x' + w^2 x = f(t)."""
    X = S.unknown(t)
    S.back(D(X, t, 2) + 2 * b * D(X, t) + w**2 * X)
    S.start(X, t, 2)


@law('mechanics')
def potential_from_force(S):
    """F = -dU/dx: find the potential energy."""
    U = S.unknown(x)
    S.back(-D(U, x))


@law('mechanics')
def force_from_potential(S):
    """F = -dU/dx: find the force."""
    U = S.expr(x)
    F = S.unknown(x, truth=sp.diff(-U, x))
    S.eq(F, -D(U, x))


@law('mechanics')
def first_integral(S):
    """A conserved quantity Q(x, y) of the flow x' = f, y' = g."""
    Q = S.unknown(x, y, ops=(1, 4))
    q0 = S.truth[0]
    mult = 1 if S.rng.random() < 0.6 else S.expr(x, y, ops=(1, 2))
    f, gg = mult * sp.diff(q0, y), -mult * sp.diff(q0, x)
    if f == 0 or gg == 0:
        raise LangError('degenerate flow')
    S.eq(f * D(Q, x) + gg * D(Q, y), sp.Integer(0))
    S.conds.append(('nonconst', 0))


# ------------------------------------------------------------------ gravity
@law('gravity')
def poisson_radial(S):
    """Spherical Poisson equation: (1/r^2)(r^2 phi')' = 4 pi G rho(r)."""
    P = S.unknown(r)
    S.back(D(r**2 * D(P, r), r) / r**2)


@law('gravity')
def gauss_radial(S):
    """Gauss's law for a radial field: (1/r^2)(r^2 g)' = -4 pi G rho(r)."""
    F = S.unknown(r)
    S.back(D(r**2 * F, r) / r**2)


# --------------------------------------------------------- electromagnetism
@law('em')
def poisson_2d(S):
    """Laplacian of the potential = -charge density."""
    P = S.unknown(x, y)
    S.back(D(P, x, 2) + D(P, y, 2))


@law('em')
def potential_from_field(S):
    """E = -grad(phi): find the potential of a given field."""
    P = S.unknown(x, y)
    S.back(-D(P, x))
    S.back(-D(P, y))


@law('em')
def gauss(S):
    """Charge density = divergence of the field."""
    ex, ey = S.expr(x, y, ops=(1, 4)), S.expr(x, y, ops=(1, 4))
    R = S.unknown(x, y, truth=sp.diff(ex, x) + sp.diff(ey, y))
    S.eq(R, D(ex, x) + D(ey, y))


@law('em')
def curl(S):
    """B = curl(A) in the plane."""
    ax, ay = S.expr(x, y, ops=(1, 4)), S.expr(x, y, ops=(1, 4))
    B = S.unknown(x, y, truth=sp.diff(ay, x) - sp.diff(ax, y))
    S.eq(B, D(ay, x) - D(ax, y))


@law('em')
def continuity(S):
    """Charge conservation: d(rho)/dt + dJ/dx = 0, find rho."""
    pot = S.expr(x, t)
    R = S.unknown(x, t, truth=sp.diff(pot, x))
    S.eq(D(R, t) + D(sp.diff(-pot, t), x), sp.Integer(0))


@law('em')
def cyclotron(S):
    """A charge in a magnetic field with extra forces: two coupled equations."""
    X, Y = S.unknown(t, ops=(1, 4)), S.unknown(t, ops=(1, 4))
    S.back(D(X, t, 2) - w * D(Y, t))
    S.back(D(Y, t, 2) + w * D(X, t))


# -------------------------------------------------------------------- waves
@law('waves')
def wave_source(S):
    """Wave equation with a source."""
    U = S.unknown(x, t)
    S.back(D(U, t, 2) - c**2 * D(U, x, 2))


@law('waves')
def helmholtz(S):
    """Standing waves: u'' + k^2 u = s(x)."""
    U = S.unknown(x)
    S.back(D(U, x, 2) + k**2 * U)


@law('waves')
def advection(S):
    """u_t + c u_x = 0 with a starting profile: the profile travels."""
    shape = S.expr(x)
    U = S.unknown(x, t, truth=shape.subs(x, x - c * t))
    S.eq(D(U, t) + c * D(U, x), sp.Integer(0))
    S.eq(sp.Subs(U, t, 0), shape)


@law('waves')
def dalembert(S):
    """Free wave equation released from rest: two travelling halves."""
    shape = S.expr(x, ops=(1, 4))
    U = S.unknown(x, t, truth=(shape.subs(x, x - c * t) + shape.subs(x, x + c * t)) / 2)
    S.eq(D(U, t, 2) - c**2 * D(U, x, 2), sp.Integer(0))
    S.eq(sp.Subs(U, t, 0), shape)
    S.eq(sp.Subs(D(U, t), t, 0), sp.Integer(0))


@law('waves')
def klein_gordon(S):
    """Klein-Gordon equation with a source: u_tt - u_xx + m^2 u = s."""
    U = S.unknown(x, t)
    S.back(D(U, t, 2) - D(U, x, 2) + m**2 * U)


@law('waves')
def telegraph(S):
    """Damped waves: u_tt + 2b u_t - u_xx = s."""
    U = S.unknown(x, t)
    S.back(D(U, t, 2) + 2 * b * D(U, t) - D(U, x, 2))


# --------------------------------------------------------------------- heat
@law('heat')
def diffusion(S):
    """Heat equation with a source: u_t - a u_xx = s."""
    U = S.unknown(x, t)
    S.back(D(U, t) - a * D(U, x, 2))


@law('heat')
def conduction(S):
    """Steady heat flow through a material whose conductivity varies."""
    kappa = S.expr(x, ops=(1, 2))
    U = S.unknown(x)
    S.back(D(kappa * D(U, x), x))


@law('heat')
def cooling(S):
    """Newton's cooling towards a changing surrounding temperature."""
    U = S.unknown(t)
    S.back(D(U, t) + k * U)
    S.start(U, t, 1)


@law('heat')
def fisher(S):
    """Reaction and diffusion: u_t - u_xx - u(1 - u) = s."""
    U = S.unknown(x, t, ops=(1, 4))
    S.back(D(U, t) - D(U, x, 2) - U * (1 - U))


# ------------------------------------------------------------------ quantum
def _state(S):
    """A nodeless state exp(-W) and the potential shape (W'^2 - W'')/2."""
    W = S.expr(x, ops=(1, 4))
    return W, (sp.diff(W, x)**2 - sp.diff(W, x, 2)) / 2


@law('quantum')
def potential_from_state(S):
    """Schrodinger's equation: the potential that has a given state."""
    if S.rng.random() < 0.6:
        W, shape = _state(S)
        psi = sp.exp(-W)
    else:
        psi = S.expr(x, ops=(1, 4))
        shape = sp.diff(psi, x, 2) / (2 * psi)
    U = S.unknown(x, truth=E + shape)
    S.eq(-D(psi, x, 2) / 2 + U * psi, E * psi)


@law('quantum')
def ground_state(S):
    """Schrodinger's equation: the state and its energy for a given potential."""
    W, shape = _state(S)
    w0 = W.subs(x, 0)
    if not ok(w0, 12):
        raise LangError('state not finite at the origin')
    energy = rand_const(S.rng, ['E', 'w', 'k'])
    psi = S.unknown(x, truth=sp.exp(w0 - W))
    e0 = S.constant(energy)
    S.eq(-D(psi, x, 2) / 2 + expand(energy + shape) * psi, e0 * psi)
    S.eq(sp.Subs(psi, x, 0), sp.Integer(1))


@law('quantum')
def superpotential(S):
    """The partner potential of a superpotential W: (W^2 - W')/2."""
    W = S.expr(x, ops=(1, 4))
    U = S.unknown(x, truth=(W**2 - sp.diff(W, x)) / 2)
    S.eq(U, (W**2 - D(W, x)) / 2)


@law('quantum')
def hamilton_jacobi(S):
    """The classical action behind a wave: (S')^2 = 2(E - V)."""
    act = S.unknown(x, ops=(1, 4))
    S.back(D(act, x)**2, tidy=expand)


# ----------------------------------------------------------- thermodynamics
@law('thermo')
def state_from_free_energy(S):
    """Pressure and entropy from the free energy F(T, V)."""
    free = S.expr(T, V)
    P = S.unknown(T, V, truth=-sp.diff(free, V))
    Sn = S.unknown(T, V, truth=-sp.diff(free, T))
    S.eq(P, -D(free, V))
    S.eq(Sn, -D(free, T))


@law('thermo')
def free_energy_from_state(S):
    """The free energy behind a given pressure and entropy."""
    F = S.unknown(T, V)
    S.back(-D(F, V))
    S.back(-D(F, T))


@law('thermo')
def entropy_from_heat_capacity(S):
    """T dS/dT = C(T)."""
    Sn = S.unknown(T)
    S.back(T * D(Sn, T))


@law('thermo')
def energy_equation(S):
    """dU/dV = T dP/dT - P: the internal energy behind an equation of state."""
    free = S.expr(T, V, ops=(1, 4))
    P = -sp.diff(free, V)
    if P == 0:
        raise LangError('no pressure')
    U = S.unknown(T, V, truth=free - T * sp.diff(free, T))
    S.eq(D(U, V), T * D(P, T) - P)


# ----------------------------------------------------- statistical mechanics
@law('statmech')
def energy_from_partition(S):
    """U = -d(ln Z)/d(beta)."""
    Z = S.expr(be)
    U = S.unknown(be, truth=-sp.diff(sp.log(Z), be))
    S.eq(U, -D(sp.log(Z), be))


@law('statmech')
def partition_from_energy(S):
    """The partition function behind a given energy."""
    Z = S.unknown(be)
    S.back(-D(sp.log(Z), be))


@law('statmech')
def heat_capacity(S):
    """C = beta^2 d^2(ln Z)/d(beta)^2."""
    Z = S.expr(be, ops=(1, 4))
    C = S.unknown(be, truth=be**2 * sp.diff(sp.log(Z), be, 2))
    S.eq(C, be**2 * D(sp.log(Z), be, 2))


# ------------------------------------------------------------------- fluids
@law('fluids')
def stream_function(S):
    """The stream function of a flow: u = psi_y, v = -psi_x."""
    P = S.unknown(x, y)
    S.back(D(P, y))
    S.back(-D(P, x))


@law('fluids')
def incompressible(S):
    """du/dx + dv/dy = 0: the cross velocity that keeps a flow incompressible."""
    psi = S.expr(x, y)
    Vy = S.unknown(x, y, truth=-sp.diff(psi, x))
    S.eq(D(sp.diff(psi, y), x) + D(Vy, y), sp.Integer(0))


@law('fluids')
def burgers(S):
    """Burgers' equation with a source: u_t + u u_x - nu u_xx = s."""
    U = S.unknown(x, t, ops=(1, 4))
    S.back(D(U, t) + U * D(U, x) - nu * D(U, x, 2))


@law('fluids')
def pipe_flow(S):
    """Flow in a pipe: (1/r)(r u')' = -G(r)."""
    U = S.unknown(r)
    S.back(D(r * D(U, r), r) / r)


# ------------------------------------------------------------------- optics
@law('optics')
def eikonal(S):
    """The eikonal equation: |grad S|^2 = n^2."""
    act = S.unknown(x, y, ops=(1, 4))
    S.back(D(act, x)**2 + D(act, y)**2)


@law('optics')
def index_from_eikonal(S):
    """The refractive index a given wavefront needs."""
    act = S.expr(x, y, ops=(1, 4))
    val = sp.sqrt(sp.diff(act, x)**2 + sp.diff(act, y)**2)
    N = S.unknown(x, y, truth=val)
    S.eq(N, sp.sqrt(D(act, x)**2 + D(act, y)**2))


# --------------------------------------------------------------- relativity
@law('relativity')
def proper_time(S):
    """Proper time of a moving clock: (d tau/dt)^2 + v(t)^2 = 1 (c = 1)."""
    tau = S.unknown(t, ops=(1, 4))
    S.eq(D(tau, t)**2 + expand(1 - sp.diff(S.truth[0], t)**2), sp.Integer(1))


@law('relativity')
def relativistic_force(S):
    """d/dt of the relativistic momentum m v / sqrt(1 - v^2) = F(t): find v(t)."""
    v = S.unknown(t, ops=(1, 4))
    S.back(D(m * v / sp.sqrt(1 - v**2), t))


@law('relativity')
def static_metric(S):
    """Einstein's equation for a static spherical metric: (r(1 - f))' = 8 pi G r^2 rho."""
    f = S.unknown(r)
    S.back(D(r * (1 - f), r))


@law('relativity')
def expansion(S):
    """An expanding universe: a' = H(t) a, a(0) = 1."""
    grow = S.expr(t, ops=(1, 4))
    g0 = grow.subs(t, 0)
    if not ok(g0, 12):
        raise LangError('not finite at the start')
    sc = S.unknown(t, truth=sp.exp(grow - g0))
    S.eq(D(sc, t), sp.diff(grow, t) * sc)
    S.eq(sp.Subs(sc, t, 0), sp.Integer(1))


# ------------------------------------------------- unknown constants (C0)
# Added 2026-12-06 before any test run: without these, the token C0 and an
# answer that is a constant appear in no training law at all, only in the
# held-out quantum.ground_state, which would then test the format, not physics.
def _coefficient(S, coords, term, rest):
    """Given an object X, find the constant C0 in  C0 * term(X) + rest(X) = source."""
    X = S.expr(*coords)
    if term(X).doit() == 0:
        raise LangError('the constant would not be determined')
    kappa = rand_const(S.rng, ['k', 'm', 'c', 'a'])
    c0 = S.constant(kappa)
    S.eq(c0 * term(X) + rest(X), expand((kappa * term(X) + rest(X)).doit()))


@law('mechanics')
def spring_constant(S):
    """m x'' + C0 x = F(t) for a given motion: find the spring constant."""
    _coefficient(S, [t], lambda X: X, lambda X: m * D(X, t, 2))


@law('heat')
def diffusivity(S):
    """u_t - C0 u_xx = s for a given temperature field: find the diffusivity."""
    _coefficient(S, [x, t], lambda X: -D(X, x, 2), lambda X: D(X, t))


@law('waves')
def wave_speed(S):
    """u_tt - C0 u_xx = s for a given wave: find the squared speed."""
    _coefficient(S, [x, t], lambda X: -D(X, x, 2), lambda X: D(X, t, 2))


# ----------------------------------------------- random laws (sceptic's arm)
PROTECTED = set()      # operator signatures of held-out laws; gen.py fills it


def signature(lhs, U):
    """A law's operator as a set of terms in the unknown, with coefficients and
    coordinate names stripped (the same under any renaming of coordinates)."""
    import itertools
    best = None
    for perm in itertools.permutations(U.args):
        ren = {v: sp.Symbol('v%d' % i) for i, v in enumerate(perm)}
        out = set()
        for term in sp.Add.make_args(expand(lhs)):
            dep = [f for f in sp.Mul.make_args(term) if f.has(U)]
            if dep:
                out.add(str(sp.Mul(*dep).subs(ren)))
        key = tuple(sorted(out))
        best = key if best is None or key < best else best
    return best


def random_law(S):
    """A law drawn at random: no physics, only operators.

    If training on these reads unseen physics laws as well as training on
    physics does, then physics content is not what makes the model general.
    """
    rng = S.rng
    pool = [x, y, t, r, z]
    cs = rng.sample(pool, 1 if rng.random() < 0.6 else 2)
    U = S.unknown(*cs)
    v, v2 = cs[0], cs[-1]

    def term():
        kind = rng.random()
        if kind < 0.20:
            return U
        if kind < 0.45:
            return D(U, v)
        if kind < 0.65:
            return D(U, v, 2)
        if kind < 0.75:
            return D(U, v2) if v2 != v else D(U, v, 3)
        if kind < 0.82:
            return D(D(U, v), v2) if v2 != v else D(U, v, 2)
        if kind < 0.88:
            return U**2
        if kind < 0.94:
            return U * D(U, v)
        return D(U, v)**2

    def coeff():
        kind = rng.random()
        if kind < 0.45:
            return sp.Integer(1)
        if kind < 0.60:
            return sp.Integer(rng.randint(2, 4))
        if kind < 0.85:
            p = SYM[rng.choice(['a', 'b', 'c', 'k', 'm', 'w'])]
            return p**2 if rng.random() < 0.3 else p
        return rand_expr(rng, [rng.choice(cs)], ops=(0, 1))

    lhs = sum((coeff() * term() * (1 if rng.random() < 0.7 else -1)
               for _ in range(rng.randint(1, 3))), sp.Integer(0))
    if not lhs.has(U):
        raise LangError('empty law')
    if PROTECTED and signature(lhs, U) in PROTECTED:
        raise LangError('same operator as a held-out law')
    S.back(lhs)
    if len(cs) == 1 and rng.random() < 0.3:
        S.start(U, v, rng.randint(1, 2))


# ----------------------------------------------------------------- building
def build(name, rng):
    """One attempt at a problem from the named generator (may raise LangError)."""
    S = Scene(rng)
    (random_law if name == 'random.law' else LAWS[name])(S)
    for e in S.truth:
        if not ok(e, MAX_TGT):
            raise LangError('answer outside the language')
    for lhs, rhs in S.eqs:
        if not (ok(lhs) and ok(rhs)):
            raise LangError('law outside the language')
    p = Problem('solve', name, S.unknowns, S.eqs, list(S.truth), S.conds)
    if len(p.src()) > MAX_SRC or len(p.tgt()) > MAX_TGT:
        raise LangError('too long')
    return p
