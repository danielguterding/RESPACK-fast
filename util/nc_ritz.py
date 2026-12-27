# SPDX-License-Identifier: GPL-3.0-only
"""Deflated block Rayleigh-Ritz iteration with kinetic preconditioning.

Rows are Bloch vectors in a fixed plane-wave basis. The iteration can
lock a converged prefix and retain an extra block above the requested
cutoff. Always reapply the double precision operator before acceptance.
"""
import numpy as np
from time import perf_counter

from calc_w4_gpu import host, require


def cross(a, b):
    """Row Gram product a b^H. Conjugate the smaller operand."""
    if len(a) < len(b):
        return (a.conj()@b.T).conj()
    return a@b.conj().T


def hermitian(g):
    return .5*(g+g.conj().T)


def subtract(x, q):
    if len(q):
        x -= cross(x, q)@q


def normalize(x, xp):
    """Cholesky QR, with a spectral fallback if directions become redundant."""
    h = hermitian(cross(x, x).astype(xp.complex128))
    if xp is np:
        from scipy.linalg import solve_triangular
    else:
        from cupyx.scipy.linalg import solve_triangular
    try:
        l = xp.linalg.cholesky(h)
        if not bool(xp.min(xp.real(l.diagonal())) > (2.e-3 if x.dtype == xp.complex64 else 2.e-5)):
            raise np.linalg.LinAlgError('Dependent search directions')
        c = solve_triangular(l, xp.eye(len(x), dtype=l.dtype), lower=True)
    except np.linalg.LinAlgError:
        s, u = xp.linalg.eigh(h)
        keep = s > s[-1]*(1.e-5 if x.dtype == xp.complex64 else 1.e-12)
        c = u[:, keep].conj().T/xp.sqrt(s[keep])[:, None]
    return c.astype(x.dtype)@x


def orthogonal(x, groups, xp):
    for _ in range(2):
        for basis in groups:
            subtract(x, basis)
        norm = xp.linalg.norm(x, axis=1)
        if not bool(xp.all(xp.isfinite(norm))):
            raise ArithmeticError('Nonfinite direction')
        x /= xp.maximum(norm, 1.e-25)[:, None]
        x = normalize(x, xp)
        if not len(x):
            raise ArithmeticError('Lost all search directions')
    return x


def rotate(c, blocks):
    """Apply a small left transformation without stacking plane-wave matrices."""
    y = None
    left = 0
    for v in blocks:
        if len(v):
            term = c[:, left:left+len(v)].astype(v.dtype)@v
            if y is None:
                y = term
            else:
                y += term
            del term
            left += len(v)
    if left != c.shape[1]:
        raise ArithmeticError('Invalid subspace transformation')
    return y


def rayleigh(x, op, xp):
    ax = op(x)
    e, u = xp.linalg.eigh(hermitian(cross(ax, x).astype(xp.complex128)))
    c = u.conj().T.astype(x.dtype)
    return e, c@x, c@ax


def trial(t, n, seed, xp, dtype, offset):
    """Random seeds weighted toward the low kinetic-energy subspace."""
    if offset+3*n > len(t):
        raise ValueError('Insufficient dimension for the search space')
    count = min(len(t), 4*(n+offset))
    idx = xp.argsort(t)[:count]
    rng = xp.random.RandomState(seed)
    q = xp.zeros((n, len(t)), dtype=dtype)
    v = rng.standard_normal((n, count))+1j*rng.standard_normal((n, count))
    q[:, idx] = (v/(1.+t[idx])**2).astype(dtype)
    return q


def reduced(e, x, p, pblock, w, aw, xp):
    """Solve in span(X,P,W). X and P are Ritz-orthogonal by construction."""
    m, b, r = len(x), len(p), len(w)
    k = m+b
    h = xp.zeros((k+r, k+r), dtype=xp.complex128)
    h[:m, :m] = xp.diag(e)
    if b:
        h[m:k, m:k] = pblock
        h[k:, m:k] = cross(aw, p)
    h[k:, :m] = cross(aw, x)
    h[:k, k:] = h[k:, :k].conj().T
    h[k:, k:] = hermitian(cross(aw, w))
    ev, u = xp.linalg.eigh(h)
    # The new search history is the orthogonal projection of old X onto
    # the complement of the new Ritz block. QR in coefficient space is
    # stable even when the step becomes small. P' is H-orthogonal to X'.
    high = u[:, m:]
    q, _ = xp.linalg.qr(high[:m].conj().T, mode='reduced')
    z = high@q
    pp = hermitian((q.conj().T*ev[m:])@q)
    c = xp.concatenate([u[:, :m], z], axis=1).conj().T
    return ev[:m], c, pp


def iterate(op, low, initial, target, tolerance, maxiter, restart=14, log=True):
    """Preconditioned locally optimal block iteration with a deflated prefix.

    Supply a buffer of extra trial states beyond the requested target. A
    converged prefix is locked between restarts. On exit, the caller must
    independently check the final direct residuals. Convergence of a
    subspace does not prove that no lower eigenpair has been missed.
    """
    xp = op.xp
    if not (0 < target <= len(initial) and tolerance > 0 and maxiter > 0 and restart > 0):
        raise ValueError('Invalid target or tolerance')
    if low.dtype != op.dtype or initial.dtype != op.dtype:
        raise ValueError('Wrong solver precision')
    begin = perf_counter()
    x = initial
    locked = []
    locked_count = 0
    history = []
    for it in range(maxiter+1):
        fresh = it % restart == 0
        if fresh:
            if it:
                del ax, p, ap
            x = orthogonal(x.copy(), [low, *locked], xp)
            if locked_count+len(x) < target:
                raise ArithmeticError('Insufficient rank')
            e, x, ax = rayleigh(x, op, xp)
            p, ap, pp = x[:0], ax[:0], None
        r = ax-e.astype(op.t.dtype)[:, None]*x
        residual = xp.linalg.norm(r, axis=1)
        norms = host(xp, residual)
        if not np.all(np.isfinite(norms)):
            raise ArithmeticError('Nonfinite Ritz residual')
        upto = target-locked_count
        active = norms[:upto]
        good = np.flatnonzero(active > tolerance)
        size = int(good[0]) if len(good) else upto
        row = dict(iteration=it, active=len(x), locked=locked_count,
                   max_Ry=float(active.max()), median_Ry=float(np.median(active)),
                   first_Ry=float(active[0]), last_Ry=float(active[-1]),
                   top_Ry=float(e[upto-1]), below_tolerance=int((active<=tolerance).sum()),
                   elapsed_s=perf_counter()-begin)
        history.append(row)
        if log:
            print(f"it {it:3d} m={len(x):4d} locked={locked_count:4d}  "
                  f"r(first med max) {row['first_Ry']:.2e} {row['median_Ry']:.2e} "
                  f"{row['max_Ry']:.2e}  edge {row['top_Ry']:.9f} Ry  {row['elapsed_s']:.1f} s",
                  flush=True)
        if not len(good) or it == maxiter:
            break
        if fresh and size >= max(4, upto//10):
            locked.append(x[:size].copy())
            locked_count += size
            x, ax = x[size:].copy(), ax[size:].copy()
            e, r = e[size:], r[size:].copy()
            p, ap = x[:0], ax[:0]
        # Smooth kinetic preconditioner, positive also below the trial energy.
        den = op.t[None, :]-e.astype(op.t.dtype)[:, None]
        r /= 1.+.5*(den+xp.sqrt(1.+den*den))
        del den
        w = orthogonal(r, [low, *locked, x, p], xp)
        del r
        aw = op(w)
        e, c, pp = reduced(e, x, p, pp, w, aw, xp)
        z = rotate(c, (x, p, w))
        x, p = z[:len(e)], z[len(e):]
        del w, z
        z = rotate(c, (ax, ap, aw))
        ax, ap = z[:len(e)], z[len(e):]
        del aw, z, c
    return xp.concatenate([*locked, x], axis=0), history

def residuals(op, x, energies, prefix=None, panel=64):
    """Independent FP64 Hamiltonian action, full Gram and prefix tests."""
    xp = op.xp
    require(x.dtype == xp.complex128 and op.dtype == x.dtype and len(x) == len(energies)
            and panel > 0, 'Expected one energy per FP64 state')
    maximum = 0.
    against = 0.
    residual = []
    for start in range(0, len(x), panel):
        s = slice(start, min(start+panel, len(x)))
        y = x[s]
        r = op(y)-xp.asarray(energies[s])[:, None]*y
        residual.extend(host(xp, xp.linalg.norm(r, axis=1)).tolist())
        gram = cross(y, x)
        i = xp.arange(len(y))
        gram[i, start+i] -= 1.
        err = float(xp.max(xp.abs(gram)))
        if prefix is not None and len(prefix):
            overlap = float(xp.max(xp.abs(cross(y, prefix))))
            require(np.isfinite(overlap), 'Nonfinite prefix error')
            against = max(against, overlap)
        require(np.isfinite(err), 'Nonfinite Gram error')
        maximum = max(maximum, err)
    require(np.isfinite(residual).all(), 'Nonfinite direct residuals')
    return dict(residual_Ry=residual, max_Ry=max(residual, default=0.),
                gram=maximum, prefix_overlap=against)


def finish(op, x, low, count):
    """Rebuild the whole projected problem, then discard all accumulated Hx."""
    xp = op.xp
    z = orthogonal(x.copy(), [low], xp)
    require(len(z) > count, 'Missing upper guard')
    e, z, az = rayleigh(z, op, xp)
    del az
    values = host(xp, e)
    require(np.isfinite(values).all() and (np.diff(values) >= 0.).all(), 'Invalid Ritz values')
    check = residuals(op, z[:count], values[:count], low)
    guard = residuals(op, z[count:count+1], values[count:count+1], z[:count])
    check['guard_Ry'] = float(values[count])
    check['guard_residual_Ry'] = guard['max_Ry']
    check['gap_Ry'] = float(values[count]-values[count-1])
    check['separated_from_guard'] = bool(check['gap_Ry'] >
                                        guard['max_Ry']+check['residual_Ry'][-1])
    return values[:count], z[:count], check
