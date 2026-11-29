"""
Balanced flow decomposition by frequency bands: lanczos_filter_pe_simple for
pe_simple and lanczos_filter_pe_realistic for pe_realistic (add the class to the model
class bases). Moved here from pe_simple/diag_band_balance.py and
pe_realistic/diag_band_balance.py (Nov 2026). The parts that both families
share (the Lanczos method, the band weights, the slow projection, the band
inverse) are in the class _lanczos_filter. lanczos_filter_pe_simple no longer inherits
kernel_pe_simple and warn_pe_simple: its init_balance only sets the
background (_stratified of _common.py), init_kernel is not needed.

lanczos_filter_pe_simple
--------------

 Balanced flow decomposition by frequency bands of the model's own linear
 operator (the Lanczos filter method), for pe_simple with topography, variable f or
 any other feature of the linear dynamics that the vertical modes of
 warn.py and the kernels of kernel.py cannot represent.

 The linear operator L of the model (Coriolis, pressure gradient with the
 rigid lid, hydrostatic pressure, advection of the background
 stratification), with its masks, acts on the state X = (u, v, b). It is
 skew-adjoint in the energy inner product
   <X, Y> = sum u u' maskU + sum v v' maskV + sum b b' maskT / N^2
 (constant N^2; for variable N^2 the modal energy of the column on a flat
 bottom, or the diagonal weight 1/N^2 at the T levels with any topography,
 see init_lanczos_filter), so B = L^2 is self-adjoint with eigenvalues -omega^2, the
 squared frequencies of the linear modes. The slow subspace is spanned by the
 modes with |omega| < om_cut (geostrophic flow, topographic and Rossby waves;
 default 0.5 f0 with a transition of half width 0.3 f0, i.e. 0.2 to 0.8 f0),
 the fast subspace by those above (inertia-gravity waves). The zero order is
 the projection P on the slow subspace, the first and second order use
   K = L q(B),  q(-omega^2) = 1/omega^2 on the fast band, 0 on the slow band,
 which is 1/(i omega) on the fast modes (L v = -i omega v), minus the inverse
 of L on the fast subspace, as the nine kernels of
 kernel.py on the f-plane with a flat bottom, where the Lanczos filter method
 reproduces the kernel method. Both P X and K X are computed by the Lanczos
 method on B: m steps (2 m applications of L) give the Ritz values and the
 functions are applied to them exactly, so no spectral bounds are needed.
 The discrete modes fill the frequencies continuously (on the C-grid the high
 vertical modes have waves near the Nyquist wavenumber with omega down to
 2 f L_n/dx), so the transition between the bands is a smooth step of half
 width om_width, for which the Lanczos method converges in a few
 hundred steps (eddy100: 150 steps to round-off, without reorthogonalization),
 where a sharp cut does not converge at all. The sub-inertial discrete modes
 count as slow, in the kernel method they are waves slaved with 1/omega: on
 the flat f-plane the two methods differ by the energy of these modes (1e-4 of
 the balanced flow in eddy100 at the cutoff 0.6 f).

 The orders follow kernel.py: X0 = P X, X1 = K N(X0), X2 = K [N(X0 +
 X1) - N(X0) - N(X1) - dX1/dt + D X1] with N the advection tendencies (projected
 on the rigid lid), D the biharmonic damping of the model and dX1/dt from
 model steps (pTf1_numeric). Needs init_balance (the background
 stratification and the model steps, _init_stratification of _common.py),
 then init_lanczos_filter. One process, numpy.


lanczos_filter_sw_simple
--------------

 The Lanczos filter method for the single layer model sw_simple (Nov 2026), documented
 at the class at the end of the file.


lanczos_filter_pe_realistic
-----------------

 The Lanczos filter method of flow decomposition for pe_realistic (Nov 2026), the port
 of lanczos_filter_pe_simple (lanczos_filter.py) to the spherical or variable grid with
 topography and variable f.

 The method: the model's own linear operator L (Coriolis with coriolis_t,
 hydrostatic and rigid-lid surface pressure, advection of a background
 buoyancy by the vertical velocity of continuity) with the model's masks and
 metrics is skew-adjoint in the energy inner product (volume weighted,
 b with the weight 1/N^2 of the background), so B = L^2 is self-adjoint with
 eigenvalues -omega^2. The Lanczos method on B gives the projection P on the
 modes with |omega| < om_cut (geostrophic flow, topographic and Rossby waves;
 default 0.5 f0 with a transition of half width 0.3 f0, i.e. the band 0.2 to
 0.8 f0) and the inverse of L on the fast band, K = L q(B) with q = (1 -
 slow)/omega^2, without ever forming the modes. The orders are those of the
 kernel method of pe_simple: X0 = P X, X1 = K N(X0), X2 = K [N'(X0) X1 -
 dX1/dt + D X1], the time derivative analytic from the slow tendency of X0 +
 X1. A forcing (the slow part of the wind) is slaved like N. See
 lanczos_filter_pe_simple (lanczos_filter.py) for the derivations and
 balance_cmp1/RESULTS.md for the tests.

 Differences to pe_simple:
 * the tracer is buoyancy (temp = b, eq_of_state = 0) or T and S with an
   equation of state, then b = -g (rho - rho_back(z))/rho_0, N^2 from the EOS
   derivatives at the mean state, and lanczos_filter_apply_TS puts a balanced b back
   into T at fixed S (init_balance)
 * the background b_back(z) and N^2(z) are the horizontal mean of the state
   over the wet cells of each level (init_balance), or given; the inner
   product has the diagonal weight 1/N^2 at the T levels with any topography
   ('diag' of pe_simple, which was within 1e-3 of the exact modal norm there)
 * the rigid-lid operator also when the model runs with the implicit free
   surface (the external gravity waves are fast and leave with the divergent
   barotropic flow); the model keeps its free surface
 * the metric terms of coriolis_and_metric (u v tan phi/a) are quadratic and
   go with the nonlinear tendencies
 * single PE (the inner products are plain sums over the local arrays)

 Usage:
   M = lanczos_filter_pe_realistic(parameter); ... M.prepare_for_run(); M.set_initial_conditions(...)
   M.init_balance()                        # b_back, N^2, f0 from the state
   M.init_lanczos_filter(om_cut=0.5, om_width=0.3)   # the band and the inner product
   u, v, w, b, p, p_s = M.lanczos_filter_balanced(order, forcing=None, forcing_dot=None)
 b is the buoyancy perturbation against b_back; the model state is not changed.


The local stratification (Nov 17 2026, both 3-D classes)
---------------------------------------------------------

 With one profile N^2(z) in L the term w d(b')/dz is a non-linear term. It
 is as large as the linear term w N^2 where the local stratification differs
 from the profile by its own size (fronts, a displaced thermocline, a mixed
 layer of varying depth), and the orders then expand 1/N^2_local around
 1/N^2(z): they grow from the order on at which w enters, the second. With
   N^2(x, y, z) = N^2(z) + horizontal low-pass of d(b')/dz  (floored)
 in L (init_balance(n2_local=passes) of lanczos_filter_pe_realistic, init_lanczos_filter(n2_norm=
 'local') of lanczos_filter_pe_simple) this part of the vertical advection is linear.
 The buoyancy tendency of L is then -N^2_T (w_k dzw_k + w_k-1 dzw_k-1)/(2 dzt_k)
 with N^2_T at the T cells, exactly skew-adjoint with the weight 1/N^2_T for
 any positive N^2_T, and the difference to the model's linear tendency
 (_lanczos_filter_dL) goes with the non-linear terms, so that the sum of the two is
 unchanged. Off by default. Tests: README_new_band.md.

"""
import numpy as np
import pyOM3 as OM
from functools import partial
from pyOM3.pe_realistic.model import model as _pe_realistic
from pyOM3.density import get_rho, get_drhodT, get_drhodS
from pyOM3.pe_simple.model import model as _pe_simple
from pyOM3.diagnostics.balance._common import _grid, _stratified
from pyOM3.sw_simple.model import model as _sw_simple


def _smooth121(a, wet, passes, periodic_x=True, periodic_y=True):
    """
    passes of the 1-2-1 filter in x and y on the last two axes of a, over the
    cells with wet > 0 only (the weights are renormalized next to dry cells
    and walls); dry cells return 0. One pass has the standard deviation
    sqrt(1/2) grid distances, n passes sqrt(n/2).
    """
    a = np.asarray(a, dtype='f8'); wet = (np.asarray(wet) > 0).astype('f8')
    def sh(x, d, ax, per):
        y = np.roll(x, d, axis=ax)
        if not per:                                 # nothing comes in through a wall
            idx = [slice(None)]*x.ndim
            idx[ax] = 0 if d > 0 else -1
            y[tuple(idx)] = 0.
        return y
    def filt(x):
        x = 0.25*(sh(x, 1, -1, periodic_x) + 2*x + sh(x, -1, -1, periodic_x))
        return 0.25*(sh(x, 1, -2, periodic_y) + 2*x + sh(x, -1, -2, periodic_y))
    a = a*wet
    for _ in range(int(passes)):
        a = np.where(wet > 0, filt(a)/np.maximum(filt(wet), 1e-30), 0.)
    return a


class _lanczos_filter:
    """
    the parts of the Lanczos filter method shared by the families: the Lanczos
    method for f(B) X, the band weights, the projection on the slow band,
    the band inverse, the fields of a state and a random state
    """

    def _lanczos_filter_B(self, X):
        return self._lanczos_filter_L(self._lanczos_filter_L(X))

    def _lanczos_filter_fields(self, X):
        """u, v, w, b, p, p_s with halo from interior (u, v, b)"""
        u = self._pad(X[0])*self.maskU; v = self._pad(X[1])*self.maskV; b = self._pad(X[2])*self.maskT
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)
        # the surface pressure of the state: that of its linear tendency, which
        # for a slow state is the pressure of the geostrophic balance
        _, _, _, p_s = self.lin_tend(u, v, b)
        p = p_s[None] + self.hydrostatic(b)
        return u, v, w, b, p, p_s

    def lanczos_filter_inverse(self, F):
        """K F = L q(B) F for the tendency triple F (interior arrays), interior arrays"""
        Q, = self._lanczos(F, 'q')
        return self._lanczos_filter_L_np(Q)

    def _lanczos_filter_random(self, rng):
        """a random state in the constrained space (interior arrays)"""
        I = self._interior
        shp = (self.nz, self.ny, self.nx)
        u, v, b = [rng.standard_normal(shp) for _ in range(3)]
        du, dv, _ = self.rigid_project(self._pad(u)*self.maskU, self._pad(v)*self.maskV)
        return [I(du), I(dv), b*I(self.maskT)]

    def _lanczos(self, X, which):
        """
        f(B) X for the functions in which ('P': the slow band projection,
        'q': q(B) with q = (1 - slow)/omega^2, 'S': slow^2), by the Lanczos
        method on B = L^2 in the energy inner product (lanczos_filter_reorth: full
        reorthogonalization). X and the results are interior arrays.

        The Lanczos vectors are kept if m of them take at most lanczos_filter_store_gb
        (init_lanczos_filter, default 16 GB). Otherwise (eddy512: 1536 steps x 126 MB)
        the recursion runs twice: the first pass gives the tridiagonal matrix
        and keeps only the last two vectors, the second pass regenerates the
        same vectors and sums them up with the coefficients of the first. The
        result is the same (the same operations in the same order), at twice
        the cost. Not with full reorthogonalization, which needs all vectors.
        """
        m = self.lanczos_filter_m
        f2 = self.bal_f0**2                                # B/f0^2 has eigenvalues -(omega/f0)^2
        X = [OM.np.asarray(x) for x in X]
        n0 = np.sqrt(self._lanczos_filter_dot(X, X))
        if n0 == 0:
            return [[np.zeros(x.shape) for x in X] for _ in which]
        nbytes = m*sum(int(np.prod(x.shape)) for x in X)*8
        keep = self.lanczos_filter_reorth or nbytes <= getattr(self, 'lanczos_filter_store_gb', 16.)*1e9
        if self.lanczos_filter_reorth and nbytes > getattr(self, 'lanczos_filter_store_gb', 16.)*1e9:
            raise RuntimeError('lanczos filter: full reorthogonalization needs all %d Lanczos vectors, %.0f GB, '
                               'above lanczos_filter_store_gb = %g' % (m, nbytes/1e9, self.lanczos_filter_store_gb))

        def recursion(coef=None):
            """the Lanczos recursion; with coef the sums of coef[j][i] V_j instead of the vectors"""
            V0, V1 = None, [x/n0 for x in X]
            V = [V1] if keep and coef is None else None
            a, bet = [], []
            acc = None
            if coef is not None:
                acc = [[0 for _ in range(3)] for _ in coef]
            for j in range(m):
                if coef is not None:
                    if j >= len(coef[0]):
                        break
                    acc = [[s_ + c[j]*vv for s_, vv in zip(ac, V1)] for ac, c in zip(acc, coef)]
                    if j == len(coef[0]) - 1:
                        break
                W = [w/f2 for w in self._lanczos_filter_B(V1)]
                if j > 0:
                    W = [w - bet[-1]*vv for w, vv in zip(W, V0)]
                a.append(self._lanczos_filter_dot(W, V1))
                W = [w - a[-1]*vv for w, vv in zip(W, V1)]
                if self.lanczos_filter_reorth:
                    for Vi in V:
                        c = self._lanczos_filter_dot(W, Vi)
                        W = [w - c*vv for w, vv in zip(W, Vi)]
                ww = self._lanczos_filter_dot(W, W)
                bj = np.sqrt(max(ww, 0.)) if np.isfinite(ww) else 0.
                if coef is None and (bj < self.lanczos_filter_tol or j == m - 1):      # invariant subspace, or breakdown
                    break
                bet.append(bj)
                V0, V1 = V1, [w/bj for w in W]
                if V is not None:
                    V.append(V1)
            return a, bet, V, acc

        a, bet, V, _ = recursion()
        k = len(a)
        T = np.diag(a) + np.diag(bet[:k-1], 1) + np.diag(bet[:k-1], -1)
        ev, U = np.linalg.eigh(T)
        om = np.sqrt(np.maximum(-ev, 0.))*abs(self.bal_f0)
        slow = self._lanczos_filter_slow(om)
        e1 = U[0, :]*n0                                    # U^T e1 n0
        coef = []
        for wh in which:
            if wh == 'P':
                g = slow
            elif wh == 'S':
                # the slow part of the tendency of X0 + X1 due to F: P F + P L K F
                # = (slow + slow (-omega^2) (1 - slow)/omega^2) F = slow^2 F
                g = slow**2
            else:
                # zero on the slow band (slow = 1 exactly): a Ritz value
                # omega = 0 there gave 0/0 = NaN (1e-300**2 underflows),
                # the second order of eddy100t1_all
                fast = slow < 1.
                g = np.zeros_like(om)
                g[fast] = (1. - slow[fast])/om[fast]**2
            coef.append(U @ (g*e1))
        if V is not None:
            out = [[np.asarray(sum(c[i]*V[i][l] for i in range(k))) for l in range(3)] for c in coef]
        else:
            out = [[np.asarray(x) for x in ac] for ac in recursion(coef)[3]]
        self.lanczos_filter_its = k
        self.lanczos_filter_ritz = om
        return out

    def _lanczos_filter_slow(self, om):
        """
        the weight of the slow band at the frequency om: 1 below om_cut -
        om_width, 0 above om_cut + om_width, in between the C-infinity step
        exp(-1/x)/(exp(-1/x) + exp(-1/(1-x))). It is exactly 1 and 0 outside
        the transition, so that (1 - slow)/omega^2 of the band inverse stays
        bounded on the geostrophic modes (an error function tail there,
        divided by omega^2, blows up the first order).
        """
        if self.lanczos_filter_om_width <= 0:
            return np.where(om >= self.lanczos_filter_om_cut, 0., 1.)
        x = np.clip((om - self.lanczos_filter_om_cut + self.lanczos_filter_om_width)/(2*self.lanczos_filter_om_width), 0., 1.)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            f0 = np.where(x > 0, np.exp(-1./np.maximum(x, 1e-300)), 0.)
            f1 = np.where(x < 1, np.exp(-1./np.maximum(1. - x, 1e-300)), 0.)
        return f1/(f0 + f1)

    def lanczos_filter_project(self, u, v, b):
        """
        zero order balanced state (slow band) of the fields with halo,
        returns u, v, w, b, p, p_s. The blocked throughflow of a window is
        kept as slow (see lanczos_filter_balanced)
        """
        I = self._interior
        du, dv, _ = self.rigid_project(u*self.maskU, v*self.maskV)
        X0, = self._lanczos([I(du), I(dv), I(b)], 'P')
        return self._lanczos_filter_fields([X0[0] + I(u) - I(du), X0[1] + I(v) - I(dv), X0[2]])


class lanczos_filter_pe_simple(_lanczos_filter, _stratified, _pe_simple):

    # ------------------------------------------------------------------
    def init_balance(self, N0, nsteps=10, verbose=True, f0=None):
        """
        the background of the Lanczos filter method: N0 the background stratification
        (a number, or N^2 at the w levels, rigid lid), temp = background + b,
        nsteps the model steps of dt_mode 'model', f0 the reference Coriolis
        parameter (see init_balance of warn_pe_simple). Then init_lanczos_filter.
        """
        self._init_stratification(N0, nsteps, verbose, f0)
        return

    def _lanczos_filter_L_np(self, X):
        """L applied to interior arrays, numpy result (pe_simple: numpy only)"""
        return self._lanczos_filter_L(X)

    def init_lanczos_filter(self, om_cut=0.5, om_width=0.3, m_lanczos=300, tol=1e-9, reorth=False, n2_norm='auto', store_gb=16.,
                  dt_mode='linear', verbose=True, check=True, n2_smooth=8, n2_min=0.02):
        """
        om_cut     centre of the transition between the slow and the fast band,
                   in units of f0
        om_width   half width of the transition (a smooth step in omega, see
                   _lanczos_filter_slow), in units of f0; 0 for a sharp cut. The band
                   om_cut - om_width to om_cut + om_width must stay between
                   about 0.2 f0 and the lowest wave frequency, 0.8 f0 on the
                   C-grid: below 0.2 f0 the band inverse (1 - slow)/omega^2
                   amplifies the near-zero topographic modes (cut 0.3 with
                   width 0.4 blew up the first order on a seamount), above
                   0.8 f0 the waves are partly counted as slow (cut 0.6 with
                   width 0.4 kept 1.3e-2 of the wave state). Defaults 0.5 and
                   0.3 (Nov 8 2026; 0.6 and 0.2 before Nov 7, 0.6 and 0.4 on
                   Nov 7): the wide transition halves the reach of the filter
                   into a window (the first order then follows the zero order
                   from the wall), and the Lanczos method converges faster for
                   a smooth transition (the discrete modes fill the frequencies
                   continuously, high vertical modes near the Nyquist
                   wavenumber have omega down to 2 f L_n/dx)
        m_lanczos  maximal number of Lanczos steps per filter application
        tol        the Lanczos iterations stop when the next basis vector has a
                   norm below tol (B is scaled by 1/f0^2, the basis vectors have
                   unit energy norm): an invariant subspace is found
        reorth     full reorthogonalization of the Lanczos vectors (costs m^2 n
                   operations). Not needed for the smooth band functions: the
                   recurrence alone gives the same result to round-off (ghost
                   Ritz values carry the same function values)
        n2_norm    treatment of a variable N^2 (bal_N2w of init_balance):
                   'modal'   the modal energy of the column as inner product,
                             exact for the model's operator, flat bottom only
                   'diag'    the model's operator with the diagonal weight
                             1/N^2_T, N^2 averaged to the T levels (any
                             topography). Not exactly skew-adjoint (3e-8 on
                             B1, 1e-16 for 'modal'), which the Lanczos method
                             tolerates: on B1 with a wave the states differ
                             from 'modal' by 4e-4 (order 0) to 1e-3 (order 2)
                             of the flow. The choice for pe_realistic
                   'tlevel'  the operator with N^2 at the T levels, exactly
                             skew-adjoint with the weight 1/N^2_T, and the
                             difference to the model's operator, -(N2_k -
                             N2_k-1)(w_k - w_k-1)/4, as an expansion term in
                             the orders 1 and 2 like (f - f0) u in
                             warn.py (_lanczos_filter_dL). Inferior: the waves of
                             the model are not modes of this operator, and
                             their projection on its slow band (5e-3 of the
                             flow on B1 w34, at every order) is not corrected
                             by the expansion
                   'auto'    'modal' with a flat bottom, else 'diag'
                   (constant N^2: all coincide, nothing is done)
                   'local'   (Nov 17 2026) the local stratification of the
                             model state in L: N^2(x, y, z) = N^2(z) + the
                             horizontal low-pass of d(b)/dz (b the state's
                             buoyancy against the background), n2_smooth
                             passes of the 1-2-1 filter, not below n2_min
                             N^2(z). The operator is that of 'tlevel' with
                             this N^2, exactly skew-adjoint, the difference
                             to the model's operator with the non-linear
                             terms (_lanczos_filter_dL). Also with a constant N0 and
                             with topography. For states whose stratification
                             differs from the background by its own size: the
                             orders then no longer expand 1/N^2_local around
                             1/N^2(z) (see the module docstring). Call
                             init_lanczos_filter again for a new model state
        n2_smooth  'local': passes of the 1-2-1 filter (default 8, a standard
                   deviation of 2 grid distances; 0 to 32 passes gave the same
                   within 10 % on the front test, 128 passes lost half the gain)
        n2_min     'local': the least N^2 as a fraction of N^2(z) (default 0.02,
                   the smallest ratio of the tests)
        dt_mode    the time derivative of the first order in the second order:
                   'linear'  (default since Nov 8 2026) from the slow tendency
                             of X0 + X1, dX0/dt = L X0 + P [N(X0) + L X1] + D X0
                             (D the damping of the model), and the derivative of the quadratic N, dF1/dt = K
                             [N(X0 + dX0/dt) - N(X0) - N(dX0/dt)], no model
                             steps; in a window the model steps carried the
                             walls c_1 dt into the domain, a floor of the
                             second order
                   'model'   from bal_nsteps model steps started at X0 + X1, as
                             pTf1_numeric of warn.py
        check      test the skew-adjointness of the linear operator on random fields
        """
        self.lanczos_filter_om_cut = om_cut*abs(self.bal_f0)
        self.lanczos_filter_om_width = om_width*abs(self.bal_f0)
        # the rigid-lid projection also when the model runs with the implicit
        # free surface: its cf carries the term -1/(g dt^2), which makes the
        # solve a damped step and not a projection. The Lanczos filter method's linear
        # operator is the rigid-lid one (the external gravity waves are fast
        # and leave with the divergent barotropic flow), the model may keep
        # its free surface in the reference and emission runs
        if getattr(self, 'implicit_free_surface', False):
            # make_coeff_surf_press is jitted with the flag baked in, so the
            # term is removed by hand (pressure.py)
            self.lanczos_filter_cf = OM.add_to_array(self.cf, (1, 1, slice(None), slice(None)),
                                           1./(self.grav*self.dt**2)*self.maskT[-self.halo - 1])
        else:
            self.lanczos_filter_cf = self.cf
        if om_width > 0 and om_cut - om_width < 0.1 - 1e-6:        # 0.3 - 0.2 is below 0.1 in floating point
            raise RuntimeError('lanczos filter: the transition reaches below 0.1 f0 (om_cut - om_width = %.2f), '
                               'the band inverse is unbounded there' % (om_cut - om_width))
        self.lanczos_filter_m, self.lanczos_filter_tol, self.lanczos_filter_verbose = m_lanczos, tol, verbose
        self.lanczos_filter_reorth, self.lanczos_filter_store_gb = reorth, store_gb
        h = self.halo
        I = lambda a: np.asarray(a)[h:-h, h:-h, h:-h]
        self.lanczos_filter_w = (I(self.maskU), I(self.maskV), I(self.maskT)/self.bal_N0**2)
        self.lanczos_filter_Wu = self.lanczos_filter_Wb = None
        self.lanczos_filter_N2T = None
        self.lanczos_filter_N2loc = None
        if n2_norm == 'local':
            self.lanczos_filter_N2loc = self._lanczos_filter_local_N2(n2_smooth, n2_min)
            self._lanczos_filter_tlevel_norm(self.lanczos_filter_N2loc)
            if verbose and self.my_pe == 0:
                N2c = (self.bal_N2w if self.bal_N2w is not None else self.bal_N0**2 + np.zeros(self.nz))[:, None, None]
                r = (self.lanczos_filter_N2loc/N2c)[I(self.maskW) > 0]
                print('lanczos filter: local N^2, %d passes of the 1-2-1 filter, N^2_local/N^2(z) %.3f to %.2f (1 %%, 99 %%: %.3f, %.2f), %.1f %% of the faces at the floor'
                      % (n2_smooth, r.min(), r.max(), np.percentile(r, 1), np.percentile(r, 99),
                         100.*np.mean(r <= n2_min*(1. + 1e-12))))
        elif self.bal_N2w is not None:
            flat = not np.any(I(self.maskT) == 0)
            if n2_norm == 'auto':
                n2_norm = 'modal' if flat else 'diag'
            if n2_norm == 'modal':
                self._lanczos_filter_modal_norm()
            elif n2_norm == 'tlevel':
                self._lanczos_filter_tlevel_norm()
            elif n2_norm == 'diag':
                # the model's operator with the diagonal weight 1/N2T (the
                # weight of _lanczos_filter_tlevel_norm, the operator unchanged)
                self._lanczos_filter_tlevel_norm()
                self.lanczos_filter_N2T = None
            else:
                raise ValueError('lanczos filter: n2_norm must be modal, diag, tlevel, local or auto')
        self.lanczos_filter_n2_norm = n2_norm
        if dt_mode not in ('linear', 'model'):
            raise ValueError('lanczos filter: dt_mode must be linear or model')
        self.lanczos_filter_dt_mode = dt_mode
        self.lanczos_filter_its = 0
        if check:
            rng = np.random.default_rng(0)
            X = self._lanczos_filter_random(rng); Y = self._lanczos_filter_random(rng)
            LX, LY = self._lanczos_filter_L(X), self._lanczos_filter_L(Y)
            s = abs(self._lanczos_filter_dot(Y, LX) + self._lanczos_filter_dot(LY, X))/np.sqrt(self._lanczos_filter_dot(LX, LX)*self._lanczos_filter_dot(Y, Y))
            self.lanczos_filter_skew = s
            if verbose and self.my_pe == 0:
                print('lanczos filter: cutoff %.2f f, width %.2f f, <Y,LX> + <LY,X> = %.1e of |LX||Y|' % (om_cut, om_width, s))
        return

    def _lanczos_filter_modal_norm(self):
        """
        the energy inner product for variable N^2. The background advection
        of the model puts N^2 at the w levels, db_k = -(N2_k w_k + N2_k-1 w_k-1)/2,
        the hydrostatic pressure averages b to the w levels, so the exchange
        with the kinetic energy, sum w (b_k + b_k+1)/2, matches the change of
        sum b^2/N^2 only for constant N^2: no diagonal weight of b makes L
        skew-adjoint. The vertical modes of the column (warn.py, from
        the probe of the model's column operator) separate it, and
        L is skew-adjoint in the modal energy
          sum_n U_n^2 + V_n^2 + P_n^2/c_n^2,  u = phi U, b = psi P,
        a column-local inner product (nz x nz matrices on u, v and b). The
        buoyancy of the vertical checkerboard (b_k = (-1)^k, no pressure
        gradient, a stationary mode) gets the weight 1/N0^2. Flat bottom only:
        with topography the modes differ from column to column.
        """
        h = self.halo
        if np.any(np.asarray(self.maskT)[h:-h, h:-h, h:-h] == 0):
            raise RuntimeError('lanczos filter: variable N^2 only with a flat bottom (the modal energy)')
        nz = self.nz
        phi, psi, c2 = self.bal_phi, self.bal_psi, self.bal_c2
        Pi = np.linalg.inv(phi)
        self.lanczos_filter_Wu = Pi.T @ Pi
        cb = (-1.)**np.arange(nz)/np.sqrt(nz)
        Bb = np.concatenate([psi[:, 1:], cb[:, None]], axis=1)
        Bi = np.linalg.inv(Bb)
        wb = np.concatenate([1./c2[1:], [1./self.bal_N0**2]])
        self.lanczos_filter_Wb = Bi.T @ (wb[:, None]*Bi)
        return

    def _lanczos_filter_local_N2(self, passes, n2_min):
        """
        N^2(x, y, z) at the w levels (interior array) for n2_norm 'local': the
        background N^2(z) plus the horizontal low-pass (passes of the 1-2-1
        filter over the open faces) of the vertical difference of the
        buoyancy of the model state against the background, not below n2_min
        N^2(z). The top face (closed by the lid, no w) takes the value below.
        """
        h = self.halo
        I = lambda a: np.asarray(a)[h:-h, h:-h, h:-h]
        b = I(self.temp - self.bal_b_back)*I(self.maskT)
        N2c = (np.asarray(self.bal_N2w, dtype='f8') if self.bal_N2w is not None else self.bal_N0**2 + np.zeros(self.nz))[:, None, None]
        mT = I(self.maskT)
        op = np.zeros(b.shape); op[:-1] = mT[:-1]*mT[1:]             # faces between two wet cells
        dev = np.zeros(b.shape); dev[:-1] = (b[1:] - b[:-1])/self.dz*op[:-1]
        dev = _smooth121(dev, op, passes)
        dev[-1] = dev[-2]
        return np.maximum(N2c + dev, n2_min*N2c)

    def _lanczos_filter_tlevel_norm(self, N2w=None):
        """
        N^2 at the T levels for the operator L_T, whose buoyancy tendency is
          db_k = -N2T_k (w_k + w_k-1)/2
        with the vertical velocity at the two faces of the cell. The kinetic
        energy source of the pressure term is sum_k w_k (b_k + b_k+1)/2 over
        the w levels, which is sum_k b_k (w_k + w_k-1)/2 over the T levels, so
        L_T is skew-adjoint in the diagonal energy sum b^2/N2T, with any
        positive N2T and any masks. N2T_k is the mean of N^2 at the two faces;
        at the bottom and the top cell (one face closed) it is N^2 of the open
        face, so that L_T equals the model's operator there and the
        difference (_lanczos_filter_dL) lives in the interior cells only.
        """
        h = self.halo
        nz = self.nz
        N2w = np.asarray(self.bal_N2w if N2w is None else N2w, dtype='f8')   # at the w level above T cell k
        if N2w.ndim == 1:
            N2w = N2w[:, None, None] + np.zeros((nz, self.ny, self.nx))
        N2lo = np.concatenate([N2w[:1], N2w[:-1]], axis=0)      # at the face below T cell k
        mW = np.asarray(self.maskW)[h:-h, h:-h, h:-h]
        mWlo = np.concatenate([np.zeros_like(mW[:1]), mW[:-1]], axis=0)
        open_hi = mW > 0; open_lo = mWlo > 0
        N2T = np.where(open_hi & open_lo, 0.5*(N2w + N2lo), np.where(open_hi, N2w, N2lo))
        mT = np.asarray(self.maskT)[h:-h, h:-h, h:-h]
        self.lanczos_filter_N2T = np.where(mT > 0, N2T, self.bal_N0**2)
        self.lanczos_filter_N2Tfull = OM.np.asarray(self._pad(self.lanczos_filter_N2T))
        self.lanczos_filter_w = (self.lanczos_filter_w[0], self.lanczos_filter_w[1], mT/self.lanczos_filter_N2T)
        return

    def _lanczos_filter_dL(self, X):
        """
        the difference between the model's linear operator and L_T (interior
        arrays): zero in u and v, in b -(N2_k - N2_k-1)(w_k - w_k-1)/4 in the
        interior cells. The expansion term of the T-level treatment, zero for a
        geostrophic state (w = 0) and for constant N^2
        """
        if self.lanczos_filter_N2T is None:
            return [0.*x for x in X]
        h = self.halo
        u = self._pad(X[0])*self.maskU; v = self._pad(X[1])*self.maskV; b = self._pad(X[2])
        _, _, db, _ = self.lin_tend(u, v, b)
        db_T = self._lanczos_filter_LT_b(u, v)
        return [0.*X[0], 0.*X[1], np.asarray(db - db_T)[h:-h, h:-h, h:-h]]

    def _lanczos_filter_LT_b(self, u, v):
        """the buoyancy tendency of L_T (fields with halo)"""
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)
        return -self.lanczos_filter_N2Tfull*(w + self.rollz(w, 1))*0.5*self.maskT

    def _lanczos_filter_dot(self, X, Y):
        if self.lanczos_filter_Wu is None:
            return float(sum(np.sum(w*x*y) for w, x, y in zip(self.lanczos_filter_w, X, Y)))
        col = lambda W, a: np.einsum('kl,lji->kji', W, a)
        return float(np.sum(X[0]*col(self.lanczos_filter_Wu, Y[0])) + np.sum(X[1]*col(self.lanczos_filter_Wu, Y[1]))
                     + np.sum(X[2]*col(self.lanczos_filter_Wb, Y[2])))

    def rigid_project(self, du, dv):
        """
        removes the gradient of the surface pressure from the tendencies
        (fields with halo), so that the depth integrated tendency is
        nondivergent, returns du, dv, p_s
        """
        h = self.halo
        fpx = OM.np.sum(du*self.maskU, axis=0)*self.dz
        fpy = OM.np.sum(dv*self.maskV, axis=0)*self.dz
        fpx, fpy = self.apply_bc(fpx), self.apply_bc(fpy)
        fc = ((fpx - self.rollx(fpx, 1))/self.dx + (fpy - self.rolly(fpy, 1))/self.dy)*self.maskT[-h-1]
        # the solver stops at an absolute change of the solution (epsilon), so
        # the problem is scaled to a solution of order one (the gravest mode)
        sc = (float(OM.np.max(OM.np.abs(fc))) or 1.)*(self.nx*self.dx)**2/(4*np.pi**2*self.nz*self.dz)
        p_s, err, its = self.cg(fc/sc, OM.np.zeros_like(fc), getattr(self, 'lanczos_filter_cf', self.cf))
        self.lanczos_filter_cg_its = its
        p_s = self.apply_bc(p_s)*sc
        du = du - (self.rollx(p_s[None], -1) - p_s[None])/self.dx*self.maskU
        dv = dv - (self.rolly(p_s[None], -1) - p_s[None])/self.dy*self.maskV
        return self.apply_bc(du), self.apply_bc(dv), p_s

    def lin_tend(self, u, v, b):
        """
        the linear tendencies (du, dv, db) of the fields (with halo): Coriolis,
        hydrostatic and surface pressure gradient, advection of the background
        buoyancy by the vertical velocity of continuity
        """
        f = self.coriolis_t
        du = self.maskU*(f[None]*(v + self.rolly(v, 1))
                         + self.rollx(f, -1)[None]*self.rollx(v + self.rolly(v, 1), -1))*0.25
        dv = -self.maskV*(f[None]*(u + self.rollx(u, 1))
                          + self.rolly(f, -1)[None]*self.rolly(u + self.rollx(u, 1), -1))*0.25
        p_h = self.hydrostatic(b)
        du = du - (self.rollx(p_h, -1) - p_h)/self.dx*self.maskU
        dv = dv - (self.rolly(p_h, -1) - p_h)/self.dy*self.maskV
        du, dv, p_s = self.rigid_project(du, dv)
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)
        fe, fn, ft = self.tracer_flux_2nd(self.bal_b_back, u, v, w, self.maskU, self.maskV, self.maskW)
        db = ((fe - self.rollx(fe, 1))/self.dx + (fn - self.rolly(fn, 1))/self.dy
              + (ft - self.rollz(ft, 1))/self.dz)*self.maskT
        return du, dv, self.apply_bc(db), p_s

    def _lanczos_filter_L(self, X):
        """L applied to interior arrays"""
        h = self.halo
        u = self._pad(X[0])*self.maskU; v = self._pad(X[1])*self.maskV; b = self._pad(X[2])
        du, dv, db, _ = self.lin_tend(u, v, b)
        if self.lanczos_filter_N2T is not None:
            db = self._lanczos_filter_LT_b(u, v)
        return [np.asarray(a)[h:-h, h:-h, h:-h] for a in (du, dv, db)]

    def damp_tend(self, u, v, b):
        """the biharmonic damping tendencies of the model (fields with halo)"""
        Ah = getattr(self, 'Ahbi', 0.); Kh = getattr(self, 'Khbi', 0.)
        z = lambda a: OM.np.zeros_like(a)
        du = self.biharmonic_horizontal_tendency(u, Ah, self.maskU) if Ah else z(u)
        dv = self.biharmonic_horizontal_tendency(v, Ah, self.maskV) if Ah else z(v)
        db = self.biharmonic_horizontal_tendency(b, Kh, self.maskT) if Kh else z(b)
        return du, dv, db

    def _lanczos_filter_nonlin(self, u, v, b):
        """advection tendencies (du, dv, db), projected on the rigid lid, interior arrays"""
        h = self.halo
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)
        fe, fn, ft = self.mom_flux_2nd_u(u, u, v, w, self.maskU, self.maskV, self.maskW)
        du = ((fe - self.rollx(fe, 1))/self.dx + (fn - self.rolly(fn, 1))/self.dy
              + (ft - self.rollz(ft, 1))/self.dz)*self.maskU
        fe, fn, ft = self.mom_flux_2nd_v(v, u, v, w, self.maskU, self.maskV, self.maskW)
        dv = ((fe - self.rollx(fe, 1))/self.dx + (fn - self.rolly(fn, 1))/self.dy
              + (ft - self.rollz(ft, 1))/self.dz)*self.maskV
        fe, fn, ft = self.tracer_flux_2nd(b, u, v, w, self.maskU, self.maskV, self.maskW)
        db = ((fe - self.rollx(fe, 1))/self.dx + (fn - self.rolly(fn, 1))/self.dy
              + (ft - self.rollz(ft, 1))/self.dz)*self.maskT
        du, dv, _ = self.rigid_project(self.apply_bc(du), self.apply_bc(dv))
        return [np.asarray(a)[h:-h, h:-h, h:-h] for a in (du, dv, db)]

    def lanczos_filter_balanced(self, order=2, forcing=None, forcing_dot=None):
        """
        balanced state of the model state up to the order (0, 1 or 2),
        returns the fields (u, v, w, b, p, p_s)

        forcing      (Fu, Fv, Fb), the slow forcing of the model at the time of
                     the state as tendencies (interior arrays, Fb may be 0),
                     e.g. the wind stress on the top cell. It is slaved like
                     the nonlinear terms: X1 = K [N(X0) + F], where K F is the
                     steady forced response (L X = -F, the Ekman flow of a
                     steady wind), and its slow part P F enters the tendency
                     of X0. Only the part of the forcing that varies slowly
                     against f belongs here (a low-pass of the wind); the
                     response to the rest is near-inertial and is a wave
        forcing_dot  dF/dt at that time (interior arrays), enters the second
                     order as K dF/dt
        """
        h = self.halo
        I = lambda a: np.asarray(a)[h:-h, h:-h, h:-h]
        u, v, b, p = self.model_state()
        Fz = [0.*I(u), 0.*I(v), 0.*I(b)]
        proj = lambda F: (lambda d: [I(d[0]), I(d[1]), np.asarray(F[2]) + Fz[2]])(
            self.rigid_project(self._pad(np.asarray(F[0]) + Fz[0])*self.maskU, self._pad(np.asarray(F[1]) + Fz[1])*self.maskV))
        Fs = proj(forcing) if forcing is not None else Fz             # on the rigid lid, as the model applies it
        Fd = proj(forcing_dot) if forcing_dot is not None else Fz
        # the part of the depth-integrated flow that the walls block (a window
        # cut from a larger domain): the potential flow of the normal transport
        # at the walls. It is the balanced flow the outside imposes on the
        # window (the rigid lid has no barotropic waves) and counts as slow;
        # the projection sees the nondivergent remainder. Zero for a periodic
        # domain or closed basin, where the state is nondivergent
        du, dv, _ = self.rigid_project(u*self.maskU, v*self.maskV)
        Xphi = [I(u) - I(du), I(v) - I(dv), 0.*I(b)]
        X0 = self._lanczos_filter_fields(self._lanczos([I(du), I(dv), I(b)], 'P')[0])
        # the orders are built on the nondivergent X0 alone: the potential
        # flow has its divergence in the cells next to the walls (the blocked
        # inflow), there its vertical velocity is of order u H/dx, and the
        # advection by it through thin surface cells made the first order
        # several m/s at the walls of an icon033 window (Nov 9 2026). The
        # advection of X0 by the throughflow, a slow tendency, is left out
        Xout = self._lanczos_filter_fields([I(a) + c for a, c in zip((X0[0], X0[1], X0[3]), Xphi)])
        self.lanczos_filter_phi_rms = float(np.sqrt(self._lanczos_filter_dot(Xphi, Xphi)))
        out = list(Xout)
        if order >= 1:
            # the expansion term of the T-level treatment of N^2 (zero
            # otherwise) enters with the nonlinear tendencies, as (f - f0) u
            # in warn.py
            NX = lambda u, v, b: [a + c + f for a, c, f in zip(self._lanczos_filter_nonlin(u, v, b), self._lanczos_filter_dL([I(u), I(v), I(b)]), Fs)]
            NX0 = NX(X0[0], X0[1], X0[3])
            Q, PN = self._lanczos(NX0, 'qS')              # K = L q(B); slow tendency of X0 + X1 from N(X0)
            F1 = self._lanczos_filter_L(Q)
            X1 = self._lanczos_filter_fields(F1)
            out = [a + c for a, c in zip(out, X1)]
            if order >= 2:
                N0 = self._lanczos_filter_nonlin(X0[0], X0[1], X0[3])
                N1 = self._lanczos_filter_nonlin(X1[0], X1[1], X1[3])
                N01 = self._lanczos_filter_nonlin(X0[0] + X1[0], X0[1] + X1[1], X0[3] + X1[3])
                dL1 = self._lanczos_filter_dL([I(X1[0]), I(X1[1]), I(X1[3])])
                dF = [a - c - d + e for a, c, d, e in zip(N01, N0, N1, dL1)]
                # time derivative of the first order from model steps: the
                # first order correction K N(P Y) of the state Y at both ends
                # of the step. P K is not zero on the transition band (slow
                # and 1 - slow overlap there), so P(X0 + X1) differs from X0
                # and the correction at the start must be recomputed from
                # P(X0 + X1), as at the end; with F1 of X0 the difference
                # contained the first order content of the band divided by
                # dt, and the second order was worse than the first with
                # waves or a mixed layer (Nov 7 2026)
                if self.lanczos_filter_dt_mode == 'model':
                    Y = [X0[0] + X1[0], X0[1] + X1[1], X0[3] + X1[3]]
                    Xn = self._run(Y[0], Y[1], Y[2], X0[5] + X1[5], self.bal_nsteps)
                    Z0 = self._lanczos_filter_fields(self._lanczos([I(a) for a in Y], 'P')[0])
                    Z = self._lanczos_filter_fields(self._lanczos([I(Xn[0]), I(Xn[1]), I(Xn[2])], 'P')[0])
                    F10 = self.lanczos_filter_inverse(NX(Z0[0], Z0[1], Z0[3]))
                    F1n = self.lanczos_filter_inverse(NX(Z[0], Z[1], Z[3]))
                    dt = self.bal_nsteps*self.dt
                    dF1 = [(f1n - f10)/dt for f1n, f10 in zip(F1n, F10)]
                    if forcing_dot is not None:
                        dF1 = [a + c for a, c in zip(dF1, self.lanczos_filter_inverse(Fd))]
                else:
                    # the slow tendency of X0 + X1, L X0 + P [N(X0) + L X1] =
                    # L X0 + slow(B)^2 N(X0) (P L X1 is not zero on the
                    # transition band, where it is as large as P N(X0)), and
                    # the derivative of the quadratic N along it (exact:
                    # N(a + b) - N(a) - N(b) is the bilinear cross term),
                    # scaled to the size of X0 for the round-off of the
                    # difference
                    LX0 = self._lanczos_filter_L([I(X0[0]), I(X0[1]), I(X0[3])])
                    DX0 = [I(a) for a in self.damp_tend(X0[0], X0[1], X0[3])]   # the model damps X0 too
                    T0 = [a + c + d for a, c, d in zip(LX0, PN, DX0)]
                    sc = np.sqrt(self._lanczos_filter_dot([I(X0[0]), I(X0[1]), I(X0[3])], [I(X0[0]), I(X0[1]), I(X0[3])])
                                 /max(self._lanczos_filter_dot(T0, T0), 1e-300))
                    Td = self._lanczos_filter_fields([sc*a for a in T0])
                    Nd = self._lanczos_filter_nonlin(Td[0], Td[1], Td[3])
                    N0d = self._lanczos_filter_nonlin(X0[0] + Td[0], X0[1] + Td[1], X0[3] + Td[3])
                    dLd = self._lanczos_filter_dL([I(Td[0]), I(Td[1]), I(Td[3])])
                    dF1 = self.lanczos_filter_inverse([(a - c - d + e)/sc + f for a, c, d, e, f in zip(N0d, N0, Nd, dLd, Fd)])
                D = [I(a) for a in self.damp_tend(X1[0], X1[1], X1[3])]
                G = [d - df1 + dd for d, df1, dd in zip(dF, dF1, D)]
                X2 = self._lanczos_filter_fields(self.lanczos_filter_inverse(G))
                out = [a + c for a, c in zip(out, X2)]
        return out


class lanczos_filter_pe_realistic(_lanczos_filter, _grid, _pe_realistic):

    # ------------------------------------------------------------------
    # the background and the helpers
    def init_balance(self, b_back=None, f0=None, N2_floor=1e-8, verbose=True, n2_local=None, n2_min=0.02):
        """
        the background of the decomposition:
        b_back    buoyancy b_back(z) at the T levels (interior, length nz),
                  default the horizontal mean of b over the wet cells of each
                  level. It is horizontally uniform: a horizontal gradient of
                  the background would put u grad b_back into L, which is not
                  skew-adjoint in a diagonal energy. With an equation of state
                  (eq_of_state > 0) the background is built from the means of
                  temp and salt (see below) and b_back is ignored
        f0        the reference Coriolis frequency, default the mean of
                  |coriolis_t| over the wet surface cells; it only scales the
                  band (om_cut, om_width are in units of f0) and the Lanczos
                  problem, L itself has the local f
        N2_floor  the least N^2 of the background (the weight 1/N^2)
        n2_local  None (default): L has the profile N^2(z) alone. A number
                  (Nov 17 2026): L has the local stratification of the model
                  state, N^2(x, y, z) = N^2(z) + the horizontal low-pass of
                  d(b)/dz, b the buoyancy of the state against b_back, with
                  n2_local passes of the 1-2-1 filter over the wet cells (8:
                  a standard deviation of 2 grid distances; 0: no filter),
                  not below n2_min N^2(z) and N2_floor. The buoyancy tendency
                  of L is then -N^2_T (w_k dzw_k + w_k-1 dzw_k-1)/(2 dzt_k),
                  exactly skew-adjoint with the weight 1/N^2_T, and the
                  difference to the model's linear tendency goes with the
                  non-linear terms (_lanczos_filter_dL). For states whose
                  stratification differs from the profile by its own size
                  (fronts, eddies at 1/10 degree): the orders then do not
                  expand 1/N^2_local around 1/N^2(z), see the module docstring
        n2_min    the least local N^2 as a fraction of N^2(z) (default 0.02,
                  the smallest ratio of the tests)

        With an equation of state the buoyancy of the decomposition is
          b = -g (rho(T, S, p0) - rho_back(z))/rho_0,
        rho_back the horizontal mean of rho per level, and N^2 at the w levels
        is that of the potential density of the means, -g/rho_0 (drho/dT dT/dz
        + drho/dS dS/dz) with the derivatives of the EOS at the mean T, S and
        the level's p0 (the model's linearized tracer dynamics give db/dt =
        -w N^2 with this N^2). lanczos_filter_apply_TS puts a balanced b back into T at
        fixed S. The nonlinear tendency of b is the advection of b (the
        separate advection of T and S and the nonlinearity of the EOS are
        the same to first order).
        """
        h = self.halo
        mT = np.asarray(self.maskT)
        wet = mT[h:-h, h:-h, h:-h] > 0
        n = wet.sum(axis=(1, 2))
        def hmean(a):
            a = np.asarray(a)[h:-h, h:-h, h:-h]
            m = np.where(n > 0, (a*wet).sum(axis=(1, 2))/np.maximum(n, 1), 0.)
            for k in range(self.nz - 2, -1, -1):             # a dry level keeps the value above it
                if n[k] == 0:
                    m[k] = m[k + 1]
            return m
        dzw = np.asarray(self.dzw)[h:-h]
        if self.eq_of_state == 0:
            if b_back is None:
                b_back = hmean(self.temp)
            b_back = np.asarray(b_back, dtype='f8')
            N2w = np.zeros(self.nz)
            N2w[:-1] = (b_back[1:] - b_back[:-1])/dzw[:-1]
            self.bal_rho_back = None
        else:
            Tm, Sm = hmean(self.temp), hmean(self.salt)
            rho = get_rho(self.salt, self.temp, self.p0, self.eq_of_state)
            rhom = hmean(rho)
            p0 = np.asarray(self.p0)[h:-h, h, h] if self.p0 is not None else np.zeros(self.nz)
            rT = np.asarray(get_drhodT(Sm, Tm, p0, self.eq_of_state)) + np.zeros(self.nz)
            rS = np.asarray(get_drhodS(Sm, Tm, p0, self.eq_of_state)) + np.zeros(self.nz)
            N2w = np.zeros(self.nz)
            N2w[:-1] = -self.grav/self.rho_0*(0.5*(rT[1:] + rT[:-1])*(Tm[1:] - Tm[:-1])
                                              + 0.5*(rS[1:] + rS[:-1])*(Sm[1:] - Sm[:-1]))/dzw[:-1]
            N2w[-1] = N2w[-2]
            N2w = np.maximum(N2w, N2_floor)
            b_back = np.zeros(self.nz)                        # only its vertical differences enter
            b_back[1:] = np.cumsum(N2w[:-1]*dzw[:-1])
            # a fresh array per field: with the numpy backend asarray does not
            # copy, and the stored field would follow a later overwrite
            full = np.zeros((self.Nz, self.Ny, self.Nx)); full[h:-h] = rhom[:, None, None]
            self.bal_rho_back = self.apply_bc(OM.np.asarray(full))
            full = np.zeros((self.Nz, self.Ny, self.Nx)); full[h:-h] = rT[:, None, None]
            self.bal_rhoT = self.apply_bc(OM.np.asarray(full))
            self.bal_T_mean, self.bal_S_mean = Tm, Sm
        N2w[-1] = N2w[-2]
        N2w = np.maximum(N2w, N2_floor)
        self.bal_b_back_z = b_back
        self.bal_N2w = N2w
        self.bal_N0 = float(np.sqrt(np.mean(N2w)))
        f = np.asarray(self.coriolis_t)[h:-h, h:-h]
        wet_s = mT[-(h + 1), h:-h, h:-h] > 0
        self.bal_f0 = float(f0) if f0 is not None else float(np.mean(np.abs(f[wet_s])))
        full = np.zeros((self.Nz, self.Ny, self.Nx))
        full[h:-h] = b_back[:, None, None]
        self.bal_b_back = self.apply_bc(OM.np.asarray(full))*self.maskT
        self.bal_tau = getattr(self, 'bal_tau', 0)
        if verbose and self.my_pe == 0:
            print('balance: f0 %.3e 1/s, N0 %.3e 1/s, N^2 %.2e to %.2e' % (self.bal_f0, self.bal_N0, N2w.min(), N2w.max()))
        # the local stratification: N^2 at the w levels (interior array)
        self.bal_N2loc = None
        self.lanczos_filter_local = False
        if n2_local is not None:
            I = self._interior
            b = I(self.lanczos_filter_buoyancy())
            op = np.zeros(b.shape); op[:-1] = (mT[h:-h, h:-h, h:-h][:-1] > 0)*(mT[h:-h, h:-h, h:-h][1:] > 0)   # faces between two wet cells
            dev = np.zeros(b.shape)
            dev[:-1] = (b[1:] - b[:-1])/dzw[:-1, None, None]*op[:-1]
            dev = _smooth121(dev, op, n2_local, getattr(self, 'periodic_in_x', False), getattr(self, 'periodic_in_y', False))
            dev[-1] = dev[-2]
            N2c = N2w[:, None, None]
            self.bal_N2loc = np.maximum(np.maximum(N2c + dev, n2_min*N2c), N2_floor)
            self.bal_n2_local = (n2_local, n2_min)
            if verbose and self.my_pe == 0:
                r = (self.bal_N2loc/N2c)[op > 0]
                print('balance: local N^2, %d passes of the 1-2-1 filter, N^2_local/N^2(z) %.3f to %.2f (1 %%, 99 %%: %.3f, %.2f), %.1f %% of the faces at the floor'
                      % (n2_local, r.min(), r.max(), np.percentile(r, 1), np.percentile(r, 99),
                         100.*np.mean((self.bal_N2loc <= np.maximum(n2_min*N2c, N2_floor)*(1. + 1e-12))[op > 0])))
        return

    def lanczos_filter_buoyancy(self):
        """the buoyancy perturbation of the model state (with halo)"""
        if self.eq_of_state == 0:
            return (self.temp - self.bal_b_back)*self.maskT
        rho = get_rho(self.salt, self.temp, self.p0, self.eq_of_state)
        return -self.grav/self.rho_0*(rho - self.bal_rho_back)*self.maskT

    def lanczos_filter_apply_TS(self, B):
        """
        the balanced state B of lanczos_filter_balanced as model fields (u, v, temp,
        salt, p_s with halo): the change of the buoyancy goes into temp at
        fixed salt (delta T = delta b rho_0/(-g drho/dT) with the EOS
        derivative at the mean state of the level), salt is unchanged; with
        eq_of_state 0 temp is the buoyancy itself
        """
        db = B[3] - self.lanczos_filter_buoyancy()
        if self.eq_of_state == 0:
            temp = self.temp + db
        else:
            rT = OM.np.where(self.bal_rhoT != 0., self.bal_rhoT, -1.)      # dry cells: no division by zero (masked anyway)
            temp = self.temp + db*self.rho_0/(-self.grav*rT)*self.maskT
        return B[0], B[1], temp, self.salt, B[5]

    def _int_dev(self, a):
        h = self.halo
        return OM.np.asarray(a)[h:-h, h:-h, h:-h]

    def _pad_dev(self, a):
        h = self.halo
        return self.apply_bc(OM.np.pad(OM.np.asarray(a), h))

    def model_state(self):
        """u, v, b, p of the model state, b the buoyancy perturbation"""
        b = self.lanczos_filter_buoyancy()
        p = self.lanczos_filter_ps()[None, :, :] + self.hydrostatic(b)
        return self.u, self.v, b, p

    def lanczos_filter_ps(self):
        """the surface pressure of the model state: one 2-D field (the split-explicit
        solver carries it so, the implicit one with its time levels, bal_tau)"""
        return self.p_s if self.p_s.ndim == 2 else self.p_s[self.bal_tau]

    def init_lanczos_filter(self, om_cut=0.5, om_width=0.3, m_lanczos=300, tol=1e-9, reorth=False, verbose=True, check=True,
                  store_gb=16.):
        """
        the band and the inner product, after init_balance
        om_cut     centre of the transition between the slow and the fast band,
                   in units of f0
        om_width   half width of the transition (a smooth step in omega, see
                   _lanczos_filter_slow); the band om_cut -+ om_width must stay between
                   about 0.2 f0 and the lowest wave frequency 0.8 f0 (below,
                   the band inverse amplifies the near-zero topographic modes,
                   above, the waves count partly as slow). Defaults 0.5, 0.3
        m_lanczos  maximal number of Lanczos steps (each is two applications
                   of L); the cost is set by omega_max/d omega with omega_max
                   = c1 pi/dx and d omega the width of the transition
        tol        breakdown tolerance of the Lanczos recursion
        reorth     full reorthogonalization (slower, rarely needed)
        check      test the skew-adjointness of L on random fields
        """
        if not hasattr(self, 'bal_N2w'):
            raise RuntimeError('lanczos filter: call init_balance first')
        if om_width > 0 and om_cut - om_width < 0.1 - 1e-6:
            raise RuntimeError('lanczos filter: the transition reaches below 0.1 f0 (om_cut - om_width = %.2f), '
                               'the band inverse is unbounded there' % (om_cut - om_width))
        self.lanczos_filter_om_cut = om_cut*abs(self.bal_f0)
        self.lanczos_filter_om_width = om_width*abs(self.bal_f0)
        self.lanczos_filter_m, self.lanczos_filter_tol, self.lanczos_filter_verbose = m_lanczos, tol, verbose
        self.lanczos_filter_reorth, self.lanczos_filter_store_gb = reorth, store_gb
        h = self.halo
        I = self._interior
        # the rigid-lid pressure solver also with the implicit free surface:
        # the model's cf carries the term -1/(g dt^2) (make_coeff_surf_press is
        # jitted with the flag baked in, so the term is removed by hand)
        # (on a copy: with the numpy backend add_to_array works in place, and
        # the model's own free-surface solver would get the rigid-lid operator
        # - the emission runs of the icon033 window blew up by that, Nov 9 2026)
        if getattr(self, 'implicit_free_surface', False):
            self.lanczos_filter_cf = OM.add_to_array(OM.np.array(self.cf, copy=True), (1, 1, slice(None), slice(None)),
                                           1./(self.grav*self.dt**2)*self.maskT[-h - 1])
        else:
            self.lanczos_filter_cf = self.cf
        # the direct solver of the rigid-lid problem (numpy backend, one PE):
        # the 5-point operator of cg as a sparse matrix, factored once; the
        # iterative cg on the small 2-D problem took two thirds of the time of
        # the method (490 iterations per solve, 600 solves per Lanczos run)
        self.lanczos_filter_lu = None
        if self.n_pes_x*self.n_pes_y == 1:     # one PE, numpy or jax (OM.mpi is set whenever mpi4py is found, also for one PE);
                                               # on jax the factorization lives on the host and the 2-D right-hand side makes the round trip
            try:
                import scipy.sparse as sp
                import scipy.sparse.linalg as spl
                cf = np.asarray(self.lanczos_filter_cf)[:, :, h:-h, h:-h]
                ny, nx = cf.shape[2:]
                idx = np.arange(ny*nx).reshape(ny, nx)
                rows, cols, vals = [idx.ravel()], [idx.ravel()], [cf[1, 1].ravel()]
                for (dj, di, cj, ci) in ((1, 0, 2, 1), (-1, 0, 0, 1), (0, 1, 1, 2), (0, -1, 1, 0)):
                    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
                    jn, iin = jj + dj, ii + di
                    # a periodic direction: the neighbour across the edge (Nov 17
                    # 2026; without it the edges were walls for the solver and
                    # rigid_project was no projection in a periodic domain, the
                    # skew of the periodic jets 7e-5 instead of 1e-16)
                    if getattr(self, 'periodic_in_x', False): iin = iin % nx
                    if getattr(self, 'periodic_in_y', False): jn = jn % ny
                    ok = (jn >= 0) & (jn < ny) & (iin >= 0) & (iin < nx)       # the halo is zero (walls)
                    rows.append(idx[ok]); cols.append(idx[jn[ok], iin[ok]]); vals.append(cf[cj, ci][ok])
                A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ny*nx, ny*nx)).tolil()
                diag = np.asarray(A.diagonal())
                dry = np.where(diag == 0.)[0]
                for k in dry:                                   # dry cells: identity rows
                    A.rows[k] = [int(k)]; A.data[k] = [1.]
                wet = np.where(diag != 0.)[0]
                if len(wet):                                    # the constant is in the null space: pin one wet cell
                    k = int(wet[0]); A.rows[k] = [k]; A.data[k] = [1.]
                    self.lanczos_filter_lu_pin = k
                self.lanczos_filter_lu = spl.splu(A.tocsc())
                if verbose:
                    print('lanczos filter: direct rigid-lid solver, %d x %d, %d dry cells' % (ny, nx, len(dry)))
            except Exception as e:
                if verbose:
                    print('lanczos filter: no direct rigid-lid solver (%s), cg is used' % e)
                self.lanczos_filter_lu = None
        # the energy inner product: the cell volumes of the U, V and T points
        # and the weight 1/N^2 at the T levels, N^2 the mean of the two faces
        # of the cell (the open one at the top and bottom cell)
        vol_u = np.asarray(self.area_u*self.dzt_z + 0.*self.maskU)[h:-h, h:-h, h:-h]
        vol_v = np.asarray(self.area_v*self.dzt_z + 0.*self.maskV)[h:-h, h:-h, h:-h]
        vol_t = np.asarray(self.area_t*self.dzt_z + 0.*self.maskT)[h:-h, h:-h, h:-h]
        N2w = self.bal_N2w[:, None, None] + np.zeros((self.nz, self.ny, self.nx))
        self.lanczos_filter_local = getattr(self, 'bal_N2loc', None) is not None
        if self.lanczos_filter_local:
            N2w = self.bal_N2loc
        N2lo = np.concatenate([N2w[:1], N2w[:-1]], axis=0)
        mW = I(self.maskW)
        mWlo = np.concatenate([np.zeros_like(mW[:1]), mW[:-1]], axis=0)
        open_hi = mW > 0; open_lo = mWlo > 0
        N2T = np.where(open_hi & open_lo, 0.5*(N2w + N2lo), np.where(open_hi, N2w, N2lo))
        mT = I(self.maskT)
        self.lanczos_filter_N2T = np.where(mT > 0, N2T, self.bal_N0**2)
        self.lanczos_filter_w = (I(self.maskU)*vol_u, I(self.maskV)*vol_v, mT*vol_t/self.lanczos_filter_N2T)
        self.lanczos_filter_w_dev = [OM.np.asarray(w) for w in self.lanczos_filter_w]
        # the local stratification: N^2_T with halo for the buoyancy tendency of L
        self.lanczos_filter_N2Tfull = self._pad_dev(self.lanczos_filter_N2T) if self.lanczos_filter_local else None
        self.lanczos_filter_its = 0
        if check:
            rng = np.random.default_rng(0)
            X = self._lanczos_filter_random(rng); Y = self._lanczos_filter_random(rng)
            LX, LY = self._lanczos_filter_L_np(X), self._lanczos_filter_L_np(Y)
            s = abs(self._lanczos_filter_dot(Y, LX) + self._lanczos_filter_dot(LY, X))/np.sqrt(self._lanczos_filter_dot(LX, LX)*self._lanczos_filter_dot(Y, Y))
            self.lanczos_filter_skew = s
            if verbose and self.my_pe == 0:
                print('lanczos filter: cutoff %.2f f, width %.2f f, <Y,LX> + <LY,X> = %.1e of |LX||Y|' % (om_cut, om_width, s))
        return

    def _lanczos_filter_dot(self, X, Y):
        return float(sum(OM.np.sum(w*OM.np.asarray(x)*OM.np.asarray(y)) for w, x, y in zip(self.lanczos_filter_w_dev, X, Y)))

    def _div_t(self, fe, fn, ft):
        """divergence of fluxes at a T point (fn with cosu, as the flux routines)"""
        return ((fe - self.rollx(fe, 1))/(self.cost_y*self.dxt_x)
                + (fn - self.rolly(fn, 1))/(self.cost_y*self.dyt_y)
                + (ft - self.rollz(ft, 1))/self.dzt_z)

    @partial(OM.jaxjit, static_argnums=0)
    def _rigid_rhs(self, du, dv):
        """the divergence of the depth-integrated tendency (the right-hand side of the rigid-lid problem)"""
        h = self.halo
        fpx = OM.np.sum(du*self.maskU*self.dzt_z, axis=0)
        fpy = OM.np.sum(dv*self.maskV*self.dzt_z, axis=0)
        fpx, fpy = self.apply_bc(fpx), self.apply_bc(fpy)
        fpyc = fpy*self.cosu_y[0]
        return ((fpx - self.rollx(fpx, 1))/(self.cost_y[0]*self.dxt_x[0])
                + (fpyc - self.rolly(fpyc, 1))/(self.cost_y[0]*self.dyt_y[0]))*self.maskT[-h - 1]

    @partial(OM.jaxjit, static_argnums=0)
    def _rigid_apply(self, du, dv, p_s):
        """the tendencies without the gradient of the surface pressure p_s"""
        du = du - (self.rollx(p_s[None], -1) - p_s[None])/(self.cost_y*self.dxu_x)*self.maskU
        dv = dv - (self.rolly(p_s[None], -1) - p_s[None])/self.dyu_y*self.maskV
        return self.apply_bc(du), self.apply_bc(dv)

    def _rigid_solve(self, fc):
        """the surface pressure of the rigid-lid problem for the right-hand side fc: the direct solver when there is one, else cg"""
        h = self.halo
        if getattr(self, 'lanczos_filter_lu', None) is not None:
            rhs = np.asarray(fc)[h:-h, h:-h].ravel().copy()
            rhs[self.lanczos_filter_lu_pin] = 0.
            p_s = np.zeros(fc.shape)
            p_s[h:-h, h:-h] = self.lanczos_filter_lu.solve(rhs).reshape(fc.shape[0] - 2*h, fc.shape[1] - 2*h)
            self.lanczos_filter_cg_its = 0
            return self.apply_bc(OM.np.asarray(p_s))
        # the solver stops at an absolute change of the solution (epsilon), so
        # the problem is scaled to a solution of order one (the gravest mode)
        Lx = float(OM.np.sum(self.dxt[h:-h])); H = float(OM.np.sum(self.dzt[h:-h]))
        sc = (float(OM.np.max(OM.np.abs(fc))) or 1.)*Lx**2/(4*np.pi**2*H)
        p_s, err, its = self.cg(fc/sc, OM.np.zeros_like(fc), self.lanczos_filter_cf)
        self.lanczos_filter_cg_its = its
        return self.apply_bc(p_s)*sc

    def rigid_project(self, du, dv):
        """
        removes the gradient of the surface pressure from the tendencies
        (fields with halo), so that the depth integrated tendency is
        nondivergent, returns du, dv, p_s
        """
        p_s = self._rigid_solve(self._rigid_rhs(du, dv))
        du, dv = self._rigid_apply(du, dv, p_s)
        return du, dv, p_s

    def _coriolis(self, u, v):
        """the linear part of coriolis_and_metric (the grid-weighted averaging of pyOM2)"""
        f = self.coriolis_t[None]
        _fv = f*(v + self.rolly(v, 1))*self.dxt_x
        du = self.maskU*(_fv + self.rollx(_fv, -1))*0.25/self.dxu_x
        _fu = f*(u + self.rollx(u, 1))*self.dyt_y*self.cost_y
        dv = -self.maskV*(_fu + self.rolly(_fu, -1))*0.25/(self.dyu_y*self.cosu_y)
        return du, dv

    def lin_tend(self, u, v, b):
        """
        the linear tendencies (du, dv, db) of the fields (with halo): Coriolis,
        hydrostatic and surface pressure gradient, advection of the background
        buoyancy by the vertical velocity of continuity
        """
        if getattr(self, 'lanczos_filter_local', False) and self.lanczos_filter_N2Tfull is not None:
            du, dv, db, fc = self._lin_pre_local(u, v, b, self.lanczos_filter_N2Tfull)
        else:
            du, dv, db, fc = self._lin_pre(u, v, b)
        p_s = self._rigid_solve(fc)
        du, dv = self._rigid_apply(du, dv, p_s)
        return du, dv, db, p_s

    @partial(OM.jaxjit, static_argnums=0)
    def _lin_pre_local(self, u, v, b, N2T):
        """
        _lin_pre with the local stratification N2T (N^2 at the T cells, with
        halo; an argument, not an attribute, so that a new one is not a
        constant of the compiled function): the buoyancy tendency is
          db_k = -N2T_k (w_k dzw_k + w_k-1 dzw_k-1)/(2 dzt_k)
        with w at the two faces of the cell. The pressure term gives the
        kinetic energy sum_k w_k dzw_k (b_k + b_k+1)/2 per unit area (the
        hydrostatic relation of the model with dzw), which is sum_k dzt_k b_k
        times the bracket above, so L is skew-adjoint with the weight
        volume/N2T for any positive N2T(x, y, z) and any masks.
        """
        du, dv = self._coriolis(u, v)
        p_h = self.hydrostatic(b)
        du = du - (self.rollx(p_h, -1) - p_h)/(self.cost_y*self.dxu_x)*self.maskU
        dv = dv - (self.rolly(p_h, -1) - p_h)/self.dyu_y*self.maskV
        fc = self._rigid_rhs(du, dv)
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)*self.dzw_z
        db = -N2T*(w + self.rollz(w, 1))*0.5/self.dzt_z*self.maskT
        return du, dv, self.apply_bc(db), fc

    def _lanczos_filter_dL(self, X):
        """
        the model's linear tendency minus that of L with the local
        stratification (interior arrays): zero in u and v, in b the vertical
        advection of the profile minus -N2T (w dzw averaged to the cell)/dzt.
        It goes with the non-linear terms, as (f - f0) u in warn.py; zeros
        without the local stratification
        """
        if not getattr(self, 'lanczos_filter_local', False):
            return [0.*np.asarray(x) for x in X]
        I = self._interior
        u = self._pad(X[0])*self.maskU; v = self._pad(X[1])*self.maskV; b = self._pad(X[2])
        db_m = self._lin_pre(u, v, b)[2]
        db_l = self._lin_pre_local(u, v, b, self.lanczos_filter_N2Tfull)[2]
        return [0.*np.asarray(X[0]), 0.*np.asarray(X[1]), I(db_m) - I(db_l)]

    @partial(OM.jaxjit, static_argnums=0)
    def _lin_pre(self, u, v, b):
        """the part of lin_tend before the rigid-lid solve, one jitted call on jax"""
        du, dv = self._coriolis(u, v)
        p_h = self.hydrostatic(b)
        du = du - (self.rollx(p_h, -1) - p_h)/(self.cost_y*self.dxu_x)*self.maskU
        dv = dv - (self.rolly(p_h, -1) - p_h)/self.dyu_y*self.maskV
        fc = self._rigid_rhs(du, dv)
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)
        fe, fn, ft = self.tracer_flux_2nd(self.bal_b_back, u, v, w, self.maskU, self.maskV, self.maskW)
        db = self._div_t(fe, fn, ft)*self.maskT
        return du, dv, self.apply_bc(db), fc

    def _lanczos_filter_L_np(self, X):
        """L applied to interior arrays, numpy result"""
        return [np.asarray(a) for a in self._lanczos_filter_L(X)]

    def _lanczos_filter_L(self, X):
        """L applied to interior arrays (of the backend: on jax the result stays on the device)"""
        I = self._int_dev
        u = self._pad_dev(X[0])*self.maskU; v = self._pad_dev(X[1])*self.maskV; b = self._pad_dev(X[2])
        du, dv, db, _ = self.lin_tend(u, v, b)
        return [I(du), I(dv), I(db)]

    def damp_tend(self, u, v, b):
        """the horizontal biharmonic damping tendencies of the model (fields with halo)"""
        z = lambda a: OM.np.zeros_like(a)
        du, dv, db = z(u), z(v), z(b)
        if hasattr(self, 'Ahbi'):
            un, vn = self.biharmonic_momentum(u, v, self.Ahbi, self.maskU, self.maskV)
            du, dv = (un - u)/self.dt, (vn - v)/self.dt
        if hasattr(self, 'Khbi'):
            db = (self.biharmonic_horizontal(b, self.Khbi, self.maskT) - b)/self.dt
        return du, dv, db

    def _lanczos_filter_nonlin(self, u, v, b):
        """advection tendencies and the metric terms (du, dv, db), projected on the rigid lid, interior arrays"""
        I = self._interior
        w = self.vertical_velocity(u, v, OM.np.zeros_like(u), self.maskW)
        fe, fn, ft = self.mom_flux_2nd_u(u, u, v, w, self.maskU, self.maskV, self.maskW)
        du = ((fe - self.rollx(fe, 1)) + (fn - self.rolly(fn, 1)) + (ft - self.rollz(ft, 1)))*self.maskU/(self.area_u*self.dzt_z)
        fe, fn, ft = self.mom_flux_2nd_v(v, u, v, w, self.maskU, self.maskV, self.maskW)
        dv = ((fe - self.rollx(fe, 1)) + (fn - self.rolly(fn, 1)) + (ft - self.rollz(ft, 1)))*self.maskV/(self.area_v*self.dzt_z)
        if self.coord_degree:                              # the metric terms, quadratic
            cu, cv = self.coriolis_and_metric(u, v, self.coriolis_t, self.maskU, self.maskV)
            lu, lv = self._coriolis(u, v)
            du = du + (cu - lu); dv = dv + (cv - lv)
        fe, fn, ft = self.tracer_flux_2nd(b, u, v, w, self.maskU, self.maskV, self.maskW)
        db = self._div_t(fe, fn, ft)*self.maskT
        du, dv, _ = self.rigid_project(self.apply_bc(du), self.apply_bc(dv))
        return [I(du), I(dv), I(db)]

    def lanczos_filter_fast_tendency(self, u, v, b, forcing=None):
        """
        the fast tendency of a state (fields with halo, b against b_back):
          r = (1 - P) [L X + N(X) + F]
        as interior arrays (du, dv, db). It is zero for a perfectly balanced
        state (the slaved parts cancel the fast tendency), and what remains
        is the rate at which the state generates waves: r/f is the wave
        velocity per inertial period/2 pi, the one-step form of the emission
        test. The forcing F (interior tendencies) is the slow wind as in
        lanczos_filter_balanced. One tendency evaluation and one Lanczos run.
        """
        I = self._interior
        # the throughflow (the potential flow of the transport the walls
        # block) is taken out first, as in lanczos_filter_balanced: its divergence sits
        # in the wall cells, where its vertical velocity through the thin
        # surface cells makes N(X) large and meaningless (on an icon033
        # window it was the whole fast tendency of the top 100 m, Nov 9 2026)
        du, dv, _ = self.rigid_project(u*self.maskU, v*self.maskV)
        LX = self._lanczos_filter_L_np([I(du), I(dv), I(b)])
        NX = self._lanczos_filter_nonlin(du, dv, b)
        T = [a + c + d for a, c, d in zip(LX, NX, self._lanczos_filter_dL([I(du), I(dv), I(b)]))]   # the full tendency, whatever N^2 L has
        if forcing is not None:
            T = [a + np.asarray(f) for a, f in zip(T, forcing)]
        PT, = self._lanczos(T, 'P')
        return [a - c for a, c in zip(T, PT)]

    def lanczos_filter_quality(self, B, forcing=None, state=None):
        """
        quality of a balanced state B (lanczos_filter_balanced output) in three numbers
        and two fields:
          fast      the fast tendency of B (lanczos_filter_fast_tendency), rms over the
                    wet cells of u, v and b (b weighted with 1/N^2 as the
                    energy), as a fraction of the fast tendency of the model
                    state (or of `state` = (u, v, b) with halo): 1 means
                    nothing gained, 0 a perfectly slaved state
          fast_abs  the same in absolute terms, the rms wave velocity per
                    inertial period/2 pi, m/s (|r_u, r_v|/f)
          field     |r|/f as a 3-D interior field (m/s), where the balance
                    fails
          ratio     None here; the convergence of the orders is
                    |X2 - X1|/|X1 - X0| from the orders themselves (driver)
        """
        I = self._interior
        if state is None:
            u, v, b, _ = self.model_state()
        else:
            u, v, b = state
        r0 = self.lanczos_filter_fast_tendency(u, v, b, forcing)
        r1 = self.lanczos_filter_fast_tendency(B[0], B[1], B[3], forcing)
        f = np.abs(np.asarray(self.coriolis_t))[self.halo:-self.halo, self.halo:-self.halo]
        f = np.maximum(f, 1e-6)[None]
        nrm = lambda r: np.sqrt(self._lanczos_filter_dot(r, r))
        field = np.hypot(r1[0], r1[1])/f*I(self.maskT)
        field0 = np.hypot(r0[0], r0[1])/f*I(self.maskT)
        wet = I(self.maskT) > 0
        return dict(fast=nrm(r1)/max(nrm(r0), 1e-300), fast_abs=float(np.sqrt(np.mean(field[wet]**2))),
                    fast_abs_state=float(np.sqrt(np.mean(field0[wet]**2))), field=field, field_state=field0)

    def lanczos_filter_balanced(self, order=2, forcing=None, forcing_dot=None, forcing_mode='slab', pieces=False, stop=False,
                      stop_mask=None, friction=False):
        """
        balanced state of the model state up to the order (0, 1, 2 or more),
        returns the fields (u, v, w, b, p, p_s), b against b_back

        forcing      (Fu, Fv, Fb), the slow forcing of the model at the time of
                     the state as tendencies (interior arrays, Fb may be 0),
                     e.g. the wind stress spread over the mixed layer. It is
                     slaved like the nonlinear terms: X1 = K [N(X0) + F], K F
                     the steady forced response (the Ekman flow of a steady
                     wind), P F enters the tendency of X0. Only the part of the
                     forcing that varies slowly against f belongs here (a
                     low-pass of the wind); the response to the rest is
                     near-inertial and is a wave
        forcing_dot  dF/dt at that time (interior arrays), enters the second
                     order as K dF/dt
        forcing_mode 'band': the slaved response is K F, the band inverse
                     applied to the forcing projected on the rigid lid.
                     'slab' (default): the slaved response is the Ekman slab
                     u_E = (F_v, -F_u)/f cell by cell, the exact steady
                     response of the Coriolis term to a large-scale forcing
                     (what K F is for a horizontally uniform stress), and
                     the wind enters the slow tendency as P [F + L u_E] (the
                     Ekman pumping). In a window the slab is the choice: the
                     rigid-lid projection of F removes the Ekman transport
                     through the walls and spreads a barotropic return flow
                     over the window (a potential flow from the walls), and
                     K F then carries the wall artefact everywhere; the slab
                     has none, its blocked transport is the throughflow kept
                     as slow (Nov 9 2026)
        friction     False (default since Nov 18 2026): the balance is that of
                     the frictionless dynamics, the biharmonic friction D of
                     the model is in none of the orders. True: as before, D
                     X0 in the slow tendency of the zero order (it enters
                     the second order through dX1/dt) and K D X1 in the
                     second order. The friction is no small slow term at the
                     grid scale: Ahbi 2.7e10 damps the 2 dx scale of the
                     icon01 window (8 km) at 4.5 f. On that window the part
                     of the second order from D X0 was 2.3 cm/s rms, five
                     times all its other parts, and made the second order
                     worse than the first (quality 0.056 to more than 0.2);
                     without it the orders improve to the third (0.056,
                     0.032, 0.029, with the local stratification)
        order > 2    (Nov 17 2026) the slaved part S = X1 + X2 is iterated,
                       S <- K [N(X0 + S) + D S - dX1/dt]  (+ the slab),
                     one Lanczos run per step, with the time derivative of
                     the first order kept. A step from S = X1 is the second
                     order plus K N(X1), a third-order term; the steps are
                     not the orders of the expansion beyond the second (the
                     time derivative is not renewed), but their fixed point
                     is the state whose fast tendency vanishes for that time
                     derivative
        pieces       True: the second order also in its three pieces,
                     K [N(X0 + X1) - N(X0) - N(X1)] (the cross term), -K dX1/dt
                     (the time derivative) and K D X1 (the friction), two
                     more Lanczos runs: lanczos_filter_pieces has their norms and
                     lanczos_filter_piece_fields the pieces (interior u, v, b). The
                     balanced state is the same. The time derivative is also
                     split by its sources (Nov 18 2026, two Lanczos runs
                     each): dX1/dt is linear in the slow tendency of the
                     zero order, L X0 + P N(X0) + D X0 + the wind, so
                       time_L     from L X0 (the zero order is not steady
                                  for L: slow modes with a frequency)
                       time_N     from P N(X0), the slow non-linear tendency
                       time_D     from D X0, the friction on the zero order
                       time_wind  from the wind (its slow tendency, d/dt of
                                  the forcing and of the slab)
                     and their sum is the piece time (lanczos_filter_pieces has
                     time_sum_error, the norm of the difference relative to
                     the piece). With forcing_mode 'tendency' the slow
                     tendency of the forcing is part of time_N
        stop         True: from the second order on an order is used only
                     if the state with it has a smaller fast tendency (1 - P)
                     [L B + N(B) + F] (lanczos_filter_fast_tendency, the measure of
                     lanczos_filter_quality) than the state without it, and the orders
                     end at the first one that has not; the state of the
                     last order used is returned. One more Lanczos run per
                     order. (The size of the increments is no safe guide: on
                     the front test with the profile N^2(z) the third
                     increment was smaller than the second, but the state
                     with it had the larger fast tendency and emitted more.)
        stop_mask    interior boolean array, the cells that count in the
                     norms of the increments, pieces and fast tendencies
                     (e.g. without the rows at the walls of a window;
                     default all)

        After the call: lanczos_filter_increments, the norm of the increment of every
        order computed (the energy norm relative to the state's, the last one
        not used if the orders were ended), lanczos_filter_order_used, the order of the
        state returned, and with stop lanczos_filter_fast, the norm of the fast
        tendency of the state of every order from the first on (same length
        as lanczos_filter_increments, in units of the energy norm of the state times f0)
        """
        I = self._interior
        u, v, b, p = self.model_state()
        Fz = [0.*I(u), 0.*I(v), 0.*I(b)]
        proj = lambda F: (lambda d: [I(d[0]), I(d[1]), np.asarray(F[2]) + Fz[2]])(
            self.rigid_project(self._pad(np.asarray(F[0]) + Fz[0])*self.maskU, self._pad(np.asarray(F[1]) + Fz[1])*self.maskV))
        slab = forcing is not None and forcing_mode == 'slab'
        if slab:
            f = np.asarray(self.coriolis_t)[self.halo:-self.halo, self.halo:-self.halo]
            fU = 0.5*(f + np.roll(f, -1, axis=1)); fV = 0.5*(f + np.roll(f, -1, axis=0))   # f at the U and V points
            ekman = lambda F: [np.asarray(F[1])/fU[None]*I(self.maskU), -np.asarray(F[0])/fV[None]*I(self.maskV), Fz[2]]
            XE = ekman(forcing)
            XEd = ekman(forcing_dot) if forcing_dot is not None else Fz
            Fs, Fd = Fz, Fz
        else:
            Fs = proj(forcing) if forcing is not None else Fz
            Fd = proj(forcing_dot) if forcing_dot is not None else Fz
        # the part of the depth-integrated flow that the walls block (a window
        # cut from a larger domain): the potential flow of the normal
        # transport at the walls, the balanced flow the outside imposes on the
        # window, counts as slow; the projection sees the nondivergent rest
        du, dv, _ = self.rigid_project(u*self.maskU, v*self.maskV)
        Xphi = [I(u) - I(du), I(v) - I(dv), 0.*I(b)]
        X0 = self._lanczos_filter_fields(self._lanczos([I(du), I(dv), I(b)], 'P')[0])
        # the orders are built on the nondivergent X0 alone: the potential
        # flow has its divergence in the cells next to the walls (the blocked
        # inflow), there its vertical velocity is of order u H/dx, and the
        # advection by it through thin surface cells made the first order
        # several m/s at the walls of an icon033 window (Nov 9 2026). The
        # advection of X0 by the throughflow, a slow tendency, is left out
        Xout = self._lanczos_filter_fields([I(a) + c for a, c in zip((X0[0], X0[1], X0[3]), Xphi)])
        Xall = [I(u), I(v), I(b)]
        self.lanczos_filter_phi_rms = float(np.sqrt(self._lanczos_filter_dot(Xphi, Xphi)/max(self._lanczos_filter_dot(Xall, Xall), 1e-300)))   # relative to the state
        out = list(Xout)
        T3 = lambda B: [I(B[0]), I(B[1]), I(B[3])]
        msk = 1. if stop_mask is None else np.asarray(stop_mask, dtype='f8')
        nrm = lambda Y: float(np.sqrt(self._lanczos_filter_dot([y*msk for y in Y], [y*msk for y in Y])))
        nstate = max(nrm(Xall), 1e-300)
        self.lanczos_filter_increments, self.lanczos_filter_order_used = [], 0
        self.lanczos_filter_pieces = self.lanczos_filter_piece_fields = None
        self.lanczos_filter_fast = []
        fast = lambda B: nrm(self.lanczos_filter_fast_tendency(B[0], B[1], B[3], forcing))/(nstate*abs(self.bal_f0))
        damp = (lambda B: [I(a) for a in self.damp_tend(B[0], B[1], B[3])]) if friction else (lambda B: Fz)
        if order >= 1:
            # the difference of the model's linear tendency to L with the local
            # stratification (zero otherwise) goes with the non-linear terms
            NX = lambda u, v, b: [a + c + f for a, c, f in zip(self._lanczos_filter_nonlin(u, v, b), self._lanczos_filter_dL([I(u), I(v), I(b)]), Fs)]
            NX0 = NX(X0[0], X0[1], X0[3])
            Q, PN = self._lanczos(NX0, 'qS')              # K = L q(B); slow tendency of X0 + X1 from N(X0)
            F1 = self._lanczos_filter_L_np(Q)
            if slab:
                # the Ekman slab as the slaved response, and the slow tendency
                # of the wind P [F + L u_E] (F and the slab's Coriolis term
                # cancel, the slab's divergence pumps the stratification)
                F1 = [a + c for a, c in zip(F1, XE)]
                TF = [np.asarray(a) + c + d for a, c, d in zip(forcing, self._lanczos_filter_L_np(XE), self._lanczos_filter_dL(XE))]
                PF, = self._lanczos(TF, 'P')
                PNn = PN                                          # without the wind, for the pieces
                PN = [a + c for a, c in zip(PN, PF)]
            X1 = self._lanczos_filter_fields(F1)
            out = [a + c for a, c in zip(out, X1)]
            self.lanczos_filter_increments.append(nrm(F1)/nstate); self.lanczos_filter_order_used = 1
            if order >= 2:
                N0 = self._lanczos_filter_nonlin(X0[0], X0[1], X0[3])
                N1 = self._lanczos_filter_nonlin(X1[0], X1[1], X1[3])
                N01 = self._lanczos_filter_nonlin(X0[0] + X1[0], X0[1] + X1[1], X0[3] + X1[3])
                dF = [a - c - d + e for a, c, d, e in zip(N01, N0, N1, self._lanczos_filter_dL(T3(X1)))]
                # the slow tendency of X0 + X1, L X0 + P [N(X0) + L X1] + D X0,
                # and the derivative of the quadratic N along it (exact: the
                # bilinear cross term), scaled to the size of X0 for round-off
                LX0 = self._lanczos_filter_L_np([I(X0[0]), I(X0[1]), I(X0[3])])
                DX0 = damp(X0)
                T0 = [a + c + d for a, c, d in zip(LX0, PN, DX0)]
                sc = np.sqrt(self._lanczos_filter_dot([I(X0[0]), I(X0[1]), I(X0[3])], [I(X0[0]), I(X0[1]), I(X0[3])])
                             /max(self._lanczos_filter_dot(T0, T0), 1e-300))
                Td = self._lanczos_filter_fields([sc*a for a in T0])
                Nd = self._lanczos_filter_nonlin(Td[0], Td[1], Td[3])
                N0d = self._lanczos_filter_nonlin(X0[0] + Td[0], X0[1] + Td[1], X0[3] + Td[3])
                dLd = self._lanczos_filter_dL(T3(Td))
                dF1 = self.lanczos_filter_inverse([(a - c - d + e)/sc + f for a, c, d, e, f in zip(N0d, N0, Nd, dLd, Fd)])
                if slab and forcing_dot is not None:
                    dF1 = [a + c for a, c in zip(dF1, XEd)]       # d u_E/dt of the slab
                D = damp(X1)
                G = [d - df1 + dd for d, df1, dd in zip(dF, dF1, D)]
                F2 = self.lanczos_filter_inverse(G)
                self.lanczos_filter_increments.append(nrm(F2)/nstate)
                if pieces:
                    # K is linear: the cross term and the friction by their own
                    # Lanczos runs, the time derivative as the rest
                    Fc = self.lanczos_filter_inverse(dF); Fd_ = self.lanczos_filter_inverse(D) if friction else Fz
                    Ft = [a - c - d for a, c, d in zip(F2, Fc, Fd_)]
                    self.lanczos_filter_piece_fields = dict(cross=Fc, time=Ft, friction=Fd_)
                    self.lanczos_filter_pieces = dict(first=self.lanczos_filter_increments[0], second=self.lanczos_filter_increments[1],
                                            cross=nrm(Fc)/nstate, time=nrm(Ft)/nstate, friction=nrm(Fd_)/nstate)
                    # the time derivative by its sources: -K K [2 N(X0, T) + dL T]
                    # for every part T of the slow tendency T0 (bilinear in X0
                    # and T, so the same scale sc serves), the wind with its
                    # d/dt of the forcing and of the slab
                    def from_T(T, extra=None, slab_dot=None):
                        Tf = self._lanczos_filter_fields([sc*a for a in T])
                        Nt = self._lanczos_filter_nonlin(Tf[0], Tf[1], Tf[3])
                        N0t = self._lanczos_filter_nonlin(X0[0] + Tf[0], X0[1] + Tf[1], X0[3] + Tf[3])
                        R = [(a - c - d + e)/sc for a, c, d, e in zip(N0t, N0, Nt, self._lanczos_filter_dL(T3(Tf)))]
                        if extra is not None:
                            R = [a + c for a, c in zip(R, extra)]
                        d1 = self.lanczos_filter_inverse(R)
                        if slab_dot is not None:
                            d1 = [a + c for a, c in zip(d1, slab_dot)]
                        return [-a for a in self.lanczos_filter_inverse(d1)]
                    src = dict(time_L=from_T(LX0), time_N=from_T(PNn if slab else PN), time_D=from_T(DX0) if friction else Fz)
                    if forcing is not None or forcing_dot is not None:
                        src['time_wind'] = from_T(PF if slab else Fz, extra=Fd,
                                                  slab_dot=XEd if slab and forcing_dot is not None else None)
                    self.lanczos_filter_piece_fields.update(src)
                    self.lanczos_filter_pieces.update({k: nrm(X)/nstate for k, X in src.items()})
                    tot = [sum(c) for c in zip(*src.values())]
                    self.lanczos_filter_pieces['time_sum_error'] = nrm([a - c for a, c in zip(tot, Ft)])/max(nrm(Ft), 1e-300)
                X2 = self._lanczos_filter_fields(F2)
                out2 = [a + c for a, c in zip(out, X2)]
                if stop:
                    self.lanczos_filter_fast = [fast(out), fast(out2)]
                    if not self.lanczos_filter_fast[1] < self.lanczos_filter_fast[0]:
                        return out                                  # the second order does not improve the balance: the first order
                out = out2
                self.lanczos_filter_order_used = 2
                if order >= 3:
                    S = [a + c for a, c in zip(F1, F2)]
                    X0i = T3(X0)
                    for o in range(3, order + 1):
                        Y = self._lanczos_filter_fields([a + c for a, c in zip(X0i, S)])
                        Sf = self._lanczos_filter_fields(S)
                        DS = damp(Sf)
                        Sn = self.lanczos_filter_inverse([a + d - df1 for a, d, df1 in zip(NX(Y[0], Y[1], Y[3]), DS, dF1)])
                        if slab:
                            Sn = [a + c for a, c in zip(Sn, XE)]
                        self.lanczos_filter_increments.append(nrm([a - c for a, c in zip(Sn, S)])/nstate)
                        outn = [a + c for a, c in zip(Xout, self._lanczos_filter_fields(Sn))]
                        if stop:
                            self.lanczos_filter_fast.append(fast(outn))
                            if not self.lanczos_filter_fast[-1] < self.lanczos_filter_fast[-2]:
                                break
                        S, out = Sn, outn
                        self.lanczos_filter_order_used = o
        return out


class lanczos_filter_sw_simple(_lanczos_filter, _sw_simple):
    """
    The Lanczos filter method for sw_simple (Nov 2026): the Lanczos method of the class
    _lanczos_filter with the linear terms of the single layer model. Add the class to
    the model class bases, then init_lanczos_filter.

    The state is X = (u, v, h). L is the linear tendency of the model
    (tendency_linear: Coriolis term with its four point average, pressure
    gradient, divergence times H0). L is skew-adjoint in the energy inner
    product <X, Y> = sum u u' + sum v v' + (g/H0) sum h h', so B = L^2 is
    self-adjoint with the eigenvalues -omega^2: 0 for the geostrophic mode
    and omega^2 >= f0^2 for the gravity waves (as long as the deformation
    radius is larger than dx/2). The slow band is omega < om_cut - om_width,
    the fast band omega > om_cut + om_width (in units of f0); with the
    whole transition between 0 and f0 the result does not depend on om_cut.

    The orders are those of Warn et al. (warn_sw_simple):
      X0 = P X                              P the projection on the slow band
      X1 = K N(X0)                          K = L q(B), q = 1/omega^2 on the fast band
      X2 = K [N(X0 + X1) - N(X0) - N(X1) - dX1/dt]
    with N the non-linear tendency (tendency_nonlin). dX1/dt is the
    difference of the first order after and before nsteps model steps
    started from X0 + X1 without the mixing (time_steps(nsteps,
    mixing=False), every time scheme), both computed in the same way from
    the state, divided by nsteps dt. The biharmonic friction is not included
    (Ahbi = 0 in the tests).

    Provides:
      init_lanczos_filter(om_cut=0.5, om_width=0.3, m_lanczos=300, ...)
      lanczos_filter_zero(X)             the slow band of X = (u, v, h)
      lanczos_filter_decompose(order, X) the orders 0..order (0, 1 or 2) of X (default
                               the model state), a list of (u, v, h)
      lanczos_filter_balance(order)      the model state balanced to the order
    lanczos_filter_its is the number of Lanczos steps of the last call, lanczos_filter_ritz the
    frequencies of its Ritz values (1/s).
    """

    def init_lanczos_filter(self, om_cut=0.5, om_width=0.3, m_lanczos=300, tol=1e-9, reorth=False, f0=None,
                  nsteps=1, store_gb=16., verbose=True):
        """
        om_cut, om_width  the band: slow below om_cut - om_width, fast above
                          om_cut + om_width, in units of f0
        m_lanczos         the number of Lanczos steps (2 applications of L each)
        tol               the recursion stops when the next vector is below tol
        reorth            full reorthogonalization of the Lanczos vectors
        f0                the reference Coriolis parameter (default: that of the model)
        nsteps            model steps for the time derivative of the second order
        store_gb          the Lanczos vectors are kept up to this size, else two passes
        """
        self.bal_f0 = abs(self.f0 if f0 is None else f0)
        self.lanczos_filter_om_cut, self.lanczos_filter_om_width = om_cut*self.bal_f0, om_width*self.bal_f0
        self.lanczos_filter_m, self.lanczos_filter_tol, self.lanczos_filter_reorth = m_lanczos, tol, reorth
        self.lanczos_filter_store_gb, self.lanczos_filter_nsteps = store_gb, nsteps
        if verbose:
            c = np.sqrt(self.g*self.H0)
            print('lanczos filter: sw_simple %d x %d, f0 %.3e 1/s, L_R %.3e m = %.1f dx, slow below %.2f f0, fast above %.2f f0, %d Lanczos steps'
                  % (self.nx, self.ny, self.bal_f0, c/self.bal_f0, c/self.bal_f0/self.dx,
                     om_cut - om_width, om_cut + om_width, m_lanczos))
        return

    def _lanczos_filter_L(self, X):
        return list(self.tendency_linear(*X))

    def _lanczos_filter_L_np(self, X):
        return [np.asarray(a) for a in self.tendency_linear(*X)]

    def _lanczos_filter_dot(self, X, Y):
        return float(np.sum(np.asarray(X[0])*np.asarray(Y[0])) + np.sum(np.asarray(X[1])*np.asarray(Y[1]))
                     + self.g/self.H0*np.sum(np.asarray(X[2])*np.asarray(Y[2])))

    def _lanczos_filter_N(self, X):
        return [np.asarray(a) for a in self.tendency_nonlin(*X)]

    def lanczos_filter_zero(self, X):
        """the slow band of X = (u, v, h)"""
        return tuple(self._lanczos([np.asarray(a) for a in X], 'P')[0])

    def _lanczos_filter_first(self, X0):
        return tuple(self.lanczos_filter_inverse(self._lanczos_filter_N(X0)))

    def _lanczos_filter_run(self, X):
        """the state X after lanczos_filter_nsteps model steps (the model state is kept)"""
        keep = (self.u, self.v, self.h, self.du, self.dv, self.dh, self.du_mix, self.dv_mix, self.dh_mix)
        self.u, self.v, self.h = (OM.np.asarray(np.array(a)) for a in X)
        # new tendency levels for these steps: with numpy the steps write
        # into du, dv, dh in place, and a decomposition called from diagnose
        # changed the run that followed (Nov 17 2026)
        self.du, self.dv, self.dh = (OM.np.zeros_like(a) for a in (self.du, self.dv, self.dh))
        # without the mixing, for every time scheme (the first step of AB2 and
        # the Adams-Bashforth steps of nsteps > 2 had it)
        self.time_steps(self.lanczos_filter_nsteps, mixing=False)
        out = tuple(np.asarray(a) for a in (self.u, self.v, self.h))
        (self.u, self.v, self.h, self.du, self.dv, self.dh, self.du_mix, self.dv_mix, self.dh_mix) = keep
        return out

    def lanczos_filter_decompose(self, order=2, X=None):
        """
        the orders 0..order (0, 1 or 2) of the balanced state of X = (u, v, h)
        (default the model state), a list of (u, v, h); the model state is
        not changed
        """
        if order < 0 or order > 2: raise ValueError('lanczos filter: order 0..2')
        if X is None: X = (self.u, self.v, self.h)
        add = lambda *Xs: tuple(sum(c) for c in zip(*Xs))
        X0 = self.lanczos_filter_zero(X)
        out = [X0]
        if order >= 1:
            X1 = self._lanczos_filter_first(X0); out.append(X1)
        if order >= 2:
            Xb = add(X0, X1)
            X1m = self._lanczos_filter_first(self.lanczos_filter_zero(Xb))                      # before the model steps
            X1p = self._lanczos_filter_first(self.lanczos_filter_zero(self._lanczos_filter_run(Xb)))      # and after
            T = self.lanczos_filter_nsteps*self.dt
            Np = [a - b - c for a, b, c in zip(self._lanczos_filter_N(Xb), self._lanczos_filter_N(X0), self._lanczos_filter_N(X1))]
            G = [n - (p - m)/T for n, p, m in zip(Np, X1p, X1m)]
            out.append(tuple(self.lanczos_filter_inverse(G)))
        return out

    def lanczos_filter_balance(self, order=2):
        """the model state balanced to the given order, the orders in self.lanczos_filter_orders"""
        self.lanczos_filter_orders = self.lanczos_filter_decompose(order)
        self.u, self.v, self.h = (OM.np.asarray(sum(x[i] for x in self.lanczos_filter_orders)) for i in range(3))
        return
