"""
the Lanczos filter method on a window of a raw snapshot of a pe_realistic run
(Nov 2026; the general form of balance_cmp1/band_icon033.py, same method,
same output)

  python3 -m pyOM3.diagnostics.balance.run_window <raw_snap dir> <step n> <lon0> <lon1> <lat0> <lat1> [order]
          [--forcing] [--lowpass=2] [--emit [--periods=4] [--sponge=8]] [--lanczos=150] [--rim=N] [--edge=N] [--out=FILE]
          [--dt=S] [--Ahbi=A] [--Khbi=K] [--eq_of_state=5] [--rho_0=1024] [--free_surface=implicit|explicit [--sub_cycling=12]]
          [--era5=DIR] [--tag=T] [--start=YYYY-MM-DD] [--cycle=D] [--relwind=WIND_TAG [--u10_min=1] [--cd_max=3e-3]]
          [--n2_local=N [--n2_min=F]] [--pieces] [--stop] [--friction]

(pyOM3 on the PYTHONPATH, or the file run as a script.)

THE PARAMETERS OF THE RUN come from run_params.json in the snapshot
directory, which setups/coupled_common/run.py writes into every raw
snapshot directory since Nov 2026 (window.write_run_params): eq_of_state,
rho_0, dt, Ahbi, Khbi, the free surface (implicit or split-explicit with
sub_cycling and fb_theta), and the forcing settings of the run (ERA5: directory, tag, start date, cycle).
Every option above overrides the file, and stands in for it for older runs
without one; then --dt and --Ahbi must be given (eq_of_state 5 and rho_0
1024 are the defaults, as in band_icon033.py). The driver prints every
parameter with where it came from. dt only enters the rigid-lid term,
which cancels, and the emission runs; Ahbi (and Khbi) the emission runs and,
with --friction, the friction terms of the second order. Since Nov 18 2026
the balance is that of the frictionless dynamics (lanczos_filter_balanced(friction=
False)): on the icon01 window the friction on the zero order, which is no
slow term at the grid scale (4.5 f at 2 dx), made the second order worse
than the first. --friction restores the balance with the friction terms.
The cosPower factor of the run's friction
(biha_friction_cosPower) is NOT applied, as in band_icon033.py; the driver
prints the run's value. The window model's own physics is that of band_icon033.py
whatever the run had: no vertical mixing, superbee tracer advection, the
tracer flux through the free surface (these enter the emission runs only).

THE FORCING TERM: --forcing adds the ERA5 stress of the run (from
run_params.json), --era5=DIR does so with that directory (and --tag,
--start, --cycle where given, else the file's, else icon033, 1990-05-01,
365), low-passed with a Hann window of half width --lowpass days (default
2) around the snapshot's time, interpolated to the window and spread over
the mixed layer (Delta rho = 0.03 kg/m^3 from 10 m) as the body force F,
with dF/dt from the same window (window.era5_stress_lowpass,
mixed_layer_depth, wind_body_force). The output then ends in _F.npz and
carries the stress, the mixed layer depth and F.

--relwind=WIND_TAG (Nov 29 2026): for a run with the stress of the wind
relative to the surface current (STRESS_MODE 'relwind', the icon01 particle
runs). The forcing term is then the low-pass of that stress and not of the
ERA5 stress: tau = C |u10 - u_o| (u10 - u_o), C = min(|tau_ERA5| /
max(|u10|, --u10_min)^2, --cd_max rho_air), formed for every hour of the
window from the ERA5 stress and the wind of the files era5_<WIND_TAG>_*.nc
in the same directory (window.era5_relwind_stress_lowpass). The surface
current of the run exists only at the snapshot, so u_o is held fixed over
the window: the top cell of the zero order of the Lanczos filter method (with the
blocked throughflow), which does not depend on the forcing term and is
computed first. This keeps the jets and eddies in u_o; the near-inertial
currents drop out of the low-pass to first order, the Ekman current and the
change of the eddies within the window are left out. The driver prints a
check at the time of the snapshot, where the stress of the run is known
(the snapshot's own surface current): its rms, and the rms difference to it
of the ERA5 stress and of the stress with the fixed current; and the rms
difference of the two low-passes. The output then also carries taux_era5,
tauy_era5 (the low-pass of the ERA5 stress), uo, vo and the three stresses
of the check (tau_exact_x/y, tau_era5_now_x/y, tau_fixed_x/y).

The window is the T cells with lon0 <= xt < lon1, lat0 <= yt < lat1 of the
global grid, closed by walls, with the topography and the state of the
snapshot (window.window_model). The free surface of the window model is
the run's (or --free_surface): the balance does not depend on it (the linear operator is the
rigid-lid one in both cases, the results are identical), only the emission
runs do (the split-explicit window needs half the run's time step there,
--dt=108 for icon033). --emit runs the emission test (window.emission: the
plain pe_realistic model, superbee tracer advection, no mixing, a sponge of
--sponge cells from the walls, sampled beyond sponge + 2 cells, --periods
inertial periods; with the forcing term the low-pass stress as a steady
body force), a rough measure. --lanczos=N: the Lanczos steps (default 150,
against 600 steps P X is accurate to 3e-7 and q(B) N to 3e-5 on the icon033
window). --edge=N leaves N cells along the walls out of all printed
statistics (the fields in the npz are complete). --rim=N tapers the state
to the background over N cells from the walls; the balanced state is
meaningful beyond about 10 cells from the walls in any case.

THE LOCAL STRATIFICATION (Nov 17 2026): --n2_local=N puts the local
stratification of the snapshot into the linear operator, N^2(x, y, z) =
N^2(z) + the horizontal low-pass of d(b)/dz with N passes of the 1-2-1
filter (8: a standard deviation of 2 grid distances), not below --n2_min
(default 0.02) times N^2(z) (init_balance(n2_local=N) of lanczos_filter_pe_realistic).
Without it L has the window-mean profile N^2(z) alone, as before. For
windows whose stratification varies by its own size (fronts, eddies at 1/10
degree), where the second order grows with the profile alone.

THE SECOND ORDER IN PIECES: --pieces prints the size of the cross term
K [N(X0 + X1) - N(X0) - N(X1)], of the time derivative -K dX1/dt and of the
friction K D X1 of the second order (energy norm relative to the state's,
and the rms velocity), and writes their u and v (piece_cross_u, piece_time_u,
piece_friction_u, ..._v): which piece carries a second order that grows.
Two more Lanczos runs. The time derivative is also split by its sources
(Nov 18 2026, eight more Lanczos runs): the parts from L X0 (the zero order is
not steady for L), from the slow non-linear tendency P N(X0), from the
friction on the zero order D X0 and from the wind (piece_time_L_u,
piece_time_N_u, piece_time_D_u, piece_time_wind_u, ..._v). Their sum is the
time derivative piece.

MORE THAN TWO ORDERS AND --stop: order may be larger than 2, the slaved part
is then iterated (lanczos_filter_balanced). With --stop an order from the second on is
used only if the state with it has a smaller fast tendency than the state
without it (cells --edge from the walls left out); the orders end at the
first one that has not, and the output has the orders used.

Writes band_<n>_<lon0>_<lat0>[_F].npz (or --out) with the state and the
balanced state of every order (u, v, temp, salt, p_s of the window
interior), the fast tendency field |r|/f of the state and of every order
(fast_state, fast<o>: lanczos_filter_quality), and prints the residual per order,
the quality (the rms of |r|/f relative to the state's) and the
convergence of the orders.
"""
import os, sys, time
if __package__ in (None, ''):                    # run as a file: pyOM3 is three levels up
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
import numpy as np


DEFAULTS = dict(eq_of_state=5, rho_0=1024., free_surface='implicit', sub_cycling=12)
ERA5_DEFAULTS = dict(tag='icon033', start='1990-05-01', cycle_days=365.)
OPTIONS = ('lowpass', 'periods', 'sponge', 'lanczos', 'rim', 'edge', 'out', 'dt', 'Ahbi', 'Khbi', 'eq_of_state',
           'rho_0', 'free_surface', 'sub_cycling', 'fb_theta', 'era5', 'tag', 'start', 'cycle', 'n2_local', 'n2_min',
           'relwind', 'u10_min', 'cd_max')
FLAGS = ('--forcing', '--emit', '--pieces', '--stop', '--friction')


def parameters(path, opt):
    """
    the window's model parameters (window_model's par), the forcing settings
    (None without the forcing term) and the report lines, from the options
    opt (dict of the --key=value strings), run_params.json in path, and the
    defaults, in this order
    """
    from pyOM3.diagnostics.balance.window import read_run_params
    rp = read_run_params(path)
    run = (rp or {}).get('model', {})
    src = {}

    def get(key, conv, default=None, run_key=None, run_val=None):
        rk = run_key or key
        if key in opt:
            src[key] = '--%s' % key
            return conv(opt[key])
        if run_val is not None or rk in run:
            src[key] = 'run_params.json'
            return conv(run_val if run_val is not None else run[rk])
        if default is not None:
            src[key] = 'default'
            return conv(default)
        raise SystemExit('run_window: no %s: %s has no run_params.json with it, give --%s'
                         % (key, path, key))

    fs_run = None
    if 'explicit_free_surface' in run or 'implicit_free_surface' in run:
        fs_run = 'explicit' if run.get('explicit_free_surface') else 'implicit'
    fs = get('free_surface', str, DEFAULTS['free_surface'], run_val=fs_run)
    if fs not in ('implicit', 'explicit'):
        raise SystemExit('run_window: --free_surface=implicit or explicit')
    par = dict(eq_of_state=get('eq_of_state', int, DEFAULTS['eq_of_state']),
               rho_0=get('rho_0', float, DEFAULTS['rho_0']),
               implicit_free_surface=(fs == 'implicit'), explicit_free_surface=(fs == 'explicit'),
               sub_cycling=get('sub_cycling', int, DEFAULTS['sub_cycling']),
               # the window's own physics, whatever the run had (as band_icon033.py):
               # no vertical mixing; superbee tracer advection and the tracer flux
               # through the free surface, without which the emission runs blow up
               # at the walls (second-order advection) and in the top cells (split-
               # explicit window); the linear operator itself uses neither
               vmix_scheme='explicit', superbee_advection=True, free_surface_tracer_flux=True,
               dt=get('dt', float), Ahbi=get('Ahbi', float))
    if fs == 'explicit' and ('fb_theta' in opt or 'fb_theta' in run):
        par['fb_theta'] = get('fb_theta', float)
    if 'Khbi' in opt or float(run.get('Khbi', 0.) or 0.) != 0.:
        par['Khbi'] = get('Khbi', float)
    lines = ['parameters of %s (%s):' % (path, 'run_params.json of %s%s, written %s'
             % (rp.get('exp_name', '?'), rp.get('segment', ''), rp.get('written', '?')) if rp else 'no run_params.json')]
    for k in ('eq_of_state', 'rho_0', 'dt', 'Ahbi', 'Khbi', 'free_surface', 'sub_cycling', 'fb_theta'):
        if k in src and (k not in ('sub_cycling', 'fb_theta') or fs == 'explicit'):
            v = fs if k == 'free_surface' else par[k]
            lines.append('   %-24s %-12s (%s)' % (k, ('%g' % v) if isinstance(v, float) else v, src[k]))
    if 'biha_friction_cosPower' in run:
        lines.append('   %-24s %-12g (the run\'s, not applied in the window)' % ('biha_friction_cosPower',
                                                                                 run['biha_friction_cosPower']))
    lines.append('   window physics: no vertical mixing, superbee advection, free-surface tracer flux (fixed)')
    # the forcing term
    forcing = None
    if '--forcing' in opt.get('_flags', ()) or 'era5' in opt:
        f = (rp or {}).get('forcing') or {}
        if f and f.get('source', 'era5') != 'era5' and 'era5' not in opt:
            raise SystemExit('run_window: the run was forced by %s, the forcing term needs ERA5 (--era5=DIR)'
                             % f.get('source'))
        fsrc = {}
        def fget(key, okey, conv):
            if okey in opt:
                fsrc[key] = '--%s' % okey; return conv(opt[okey])
            if key in f and f[key] is not None:
                fsrc[key] = 'run_params.json'; return conv(f[key])
            if key in ERA5_DEFAULTS:
                fsrc[key] = 'default'; return conv(ERA5_DEFAULTS[key])
            raise SystemExit('run_window: the forcing term needs the ERA5 directory: --era5=DIR '
                             '(%s has no run_params.json with it)' % path)
        forcing = dict(dir=fget('dir', 'era5', str), tag=fget('tag', 'tag', str),
                       start=fget('start', 'start', str), cycle_days=fget('cycle_days', 'cycle', float),
                       half_width=float(opt.get('lowpass', 2.0)))
        fsrc['half_width'] = '--lowpass' if 'lowpass' in opt else 'default'
        lines.append('forcing term: ERA5 stress, low-pass')
        for k in ('dir', 'tag', 'start', 'cycle_days', 'half_width'):
            lines.append('   %-24s %-12s (%s)' % (k, forcing[k], fsrc[k]))
        if 'relwind' in opt:
            forcing.update(wind_tag=str(opt['relwind']), u10_min=float(opt.get('u10_min', 1.0)), cd_max=float(opt.get('cd_max', 3.0e-3)))
            lines[-6] = 'forcing term: stress of the wind relative to the surface current (--relwind), low-pass'
            for k in ('wind_tag', 'u10_min', 'cd_max'):
                lines.append('   %-24s %-12s (%s)' % (k, forcing[k], '--relwind' if k == 'wind_tag' else ('--%s' % k if k in opt else 'default')))
    elif 'relwind' in opt:
        raise SystemExit('run_window: --relwind needs the forcing term (--forcing or --era5=DIR)')
    return par, forcing, lines


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) < 6:
        print(__doc__)
        raise SystemExit(1)
    opt = dict(a[2:].split('=', 1) for a in argv if a.startswith('--') and '=' in a)
    opt['_flags'] = [a for a in argv if a.startswith('--') and '=' not in a]
    unknown = [k for k in opt if k != '_flags' and k not in OPTIONS] + [a for a in opt['_flags'] if a not in FLAGS]
    if unknown:
        raise SystemExit('run_window: unknown options %s (see the docstring)' % ' '.join(unknown))
    path, n = args[0], int(args[1])
    lon0, lon1, lat0, lat1 = [float(a) for a in args[2:6]]
    order = int(args[6]) if len(args) > 6 else 2
    emit = '--emit' in opt['_flags']
    pieces, stop = '--pieces' in opt['_flags'], '--stop' in opt['_flags']
    friction = '--friction' in opt['_flags']
    print('the balance: %s' % ('with the friction terms (--friction)' if friction else 'frictionless (no friction terms in the orders)'), flush=True)
    n2_local = int(opt['n2_local']) if 'n2_local' in opt else None
    rim = int(opt.get('rim', 0))
    edge = int(opt.get('edge', 0))               # cells along the walls left out of the printed statistics

    from pyOM3.diagnostics.balance.window import (read_raw, read_coords, window_model, era5_stress_lowpass,
                                                  era5_relwind_stress_lowpass, mixed_layer_depth, wind_body_force)
    PAR, ERA5, lines = parameters(path, opt)
    print('\n'.join(lines), flush=True)

    t0 = time.time()
    co = read_coords(path)
    xt, yt = co['xt'], co['yt']
    i0, i1 = int(np.searchsorted(xt, lon0)), int(np.searchsorted(xt, lon1))
    j0, j1 = int(np.searchsorted(yt, lat0)), int(np.searchsorted(yt, lat1))
    if i1 - i0 < 4 or j1 - j0 < 4:
        raise SystemExit('run_window: the window i %d:%d j %d:%d is empty or too small' % (i0, i1, j0, j1))
    snap = read_raw(path, n, window=(i0, i1, j0, j1))          # only the blocks of the window
    print('snapshot step %d, t = %.1f days, window i %d:%d j %d:%d (%d x %d x %d), read in %.0f s'
          % (n, snap['t']/86400., i0, i1, j0, j1, i1 - i0, j1 - j0, len(snap['zt']), time.time() - t0), flush=True)
    M = window_model(snap, i0, i1, j0, j1, PAR, rim=rim)
    I = M._interior
    h = M.halo
    wet = I(M.maskT) > 0
    if edge > 0:
        wet[:, :edge, :] = wet[:, -edge:, :] = wet[:, :, :edge] = wet[:, :, -edge:] = False
    print('wet cells %d of %d, f %.2e to %.2e' % (wet.sum(), wet.size, np.abs(np.asarray(M.coriolis_t)[h:-h, h:-h]).min(),
                                                np.abs(np.asarray(M.coriolis_t)[h:-h, h:-h]).max()), flush=True)
    M.init_balance(n2_local=n2_local, n2_min=float(opt.get('n2_min', 0.02)))
    M.init_lanczos_filter(om_cut=0.5, om_width=0.3, m_lanczos=int(opt.get('lanczos', 150)), verbose=True, check=True)
    u0, v0, b0, _ = M.model_state()
    F = Fd = None
    if ERA5 is not None:
        t1 = time.time()
        tx, ty, dtx, dty = era5_stress_lowpass(ERA5['dir'], ERA5['tag'], ERA5['start'], ERA5['cycle_days'], snap['t'],
                                               np.asarray(M.xt)[h:-h], np.asarray(M.yt)[h:-h], ERA5['half_width'])
        relwind = None
        if 'wind_tag' in ERA5:
            # the stress of the wind relative to the surface current. The
            # current is the top cell of the zero order (independent of the
            # forcing term), held fixed over the window of the low-pass
            mT2 = np.asarray(I(M.maskT))[-1]
            def top_T(u, v):                                   # top cell, U and V points -> T points, as the run does
                a, b = np.asarray(u)[-h-1], np.asarray(v)[-h-1]
                return (0.5*(a + np.roll(a, 1, axis=1)))[h:-h, h:-h]*mT2, (0.5*(b + np.roll(b, 1, axis=0)))[h:-h, h:-h]*mT2
            B0 = M.lanczos_filter_balanced(0, friction=friction)
            uo, vo = top_T(B0[0], B0[1])
            uo_now, vo_now = top_T(M.u, M.v)
            tx_e, ty_e = tx, ty
            tx, ty, dtx, dty, chk = era5_relwind_stress_lowpass(
                ERA5['dir'], ERA5['tag'], ERA5['wind_tag'], ERA5['start'], ERA5['cycle_days'], snap['t'],
                np.asarray(M.xt)[h:-h], np.asarray(M.yt)[h:-h], uo, vo, ERA5['half_width'],
                u10_min=ERA5['u10_min'], cd_max=ERA5['cd_max'], uo_now=uo_now, vo_now=vo_now)
            wc = wet[-1]                                       # the top level without the cells along the walls (--edge)
            r2 = lambda X, Y=None: np.sqrt(np.mean(((X[0] - (0. if Y is None else Y[0]))**2 + (X[1] - (0. if Y is None else Y[1]))**2)[wc]))
            ex = r2(chk['exact'])
            print('relative wind: surface current of the zero order rms %.3f m/s, of the snapshot %.3f m/s (top cell, without the cells along the walls)'
                  % (r2((uo, vo)), r2((uo_now, vo_now))), flush=True)
            print('relative wind, check at the time of the snapshot: stress of the run rms %.4f N/m^2; rms difference to it of the ERA5 stress %.3e (%.1f %%), '
                  'of the stress with the current of the zero order %.3e (%.1f %%)'
                  % (ex, r2(chk['exact'], chk['era5']), 100*r2(chk['exact'], chk['era5'])/max(ex, 1e-30),
                     r2(chk['exact'], chk['fixed']), 100*r2(chk['exact'], chk['fixed'])/max(ex, 1e-30)), flush=True)
            print('relative wind, low-pass: rms difference of the relative stress to the ERA5 stress %.3e N/m^2 (%.1f %% of the ERA5 low-pass)'
                  % (r2((tx, ty), (tx_e, ty_e)), 100*r2((tx, ty), (tx_e, ty_e))/max(r2((tx_e, ty_e)), 1e-30)), flush=True)
            relwind = dict(taux_era5=tx_e, tauy_era5=ty_e, uo=uo, vo=vo, tau_exact_x=chk['exact'][0], tau_exact_y=chk['exact'][1],
                           tau_era5_now_x=chk['era5'][0], tau_era5_now_y=chk['era5'][1], tau_fixed_x=chk['fixed'][0], tau_fixed_y=chk['fixed'][1])
        hml = mixed_layer_depth(M)
        F = wind_body_force(M, tx, ty, hml); Fd = wind_body_force(M, dtx, dty, hml)
        wet2 = I(M.maskT)[-1] > 0
        print('forcing term: low-pass stress (half width %.1f d) rms %.3f N/m^2, |dtau/dt| rms %.2e N/m^2/s, mixed layer %.0f m mean (%.0f to %.0f), '
              'Ekman transport tau/(rho f) %.2f m^2/s rms, %.0f s'
              % (ERA5['half_width'], np.sqrt(np.mean((tx**2 + ty**2)[wet2])), np.sqrt(np.mean((dtx**2 + dty**2)[wet2])),
                 hml[wet2].mean(), hml[wet2].min(), hml[wet2].max(),
                 np.sqrt(np.mean((np.hypot(tx, ty)/(M.rho_0*np.abs(np.asarray(M.coriolis_t)[h:-h, h:-h])))[wet2]**2)), time.time() - t1), flush=True)
    rms = lambda a: np.sqrt(np.mean(np.asarray(a)[wet]**2)) if np.asarray(a).ndim == 3 else np.sqrt(np.mean(np.asarray(a)**2))
    # copies, not views of the model arrays: the emission runs change the model state
    out = dict(u=np.array(I(M.u)), v=np.array(I(M.v)), temp=np.array(I(M.temp)), salt=np.array(I(M.salt)), p_s=np.array(M.lanczos_filter_ps())[h:-h, h:-h],
               xt=np.asarray(M.xt)[h:-h], yt=np.asarray(M.yt)[h:-h], zt=np.asarray(M.zt)[h:-h], maskT=np.array(I(M.maskT)), t=snap['t'])
    prev = []
    done = order
    for o in range(order + 1):
        t = time.time()
        B = M.lanczos_filter_balanced(o, forcing=F, forcing_dot=Fd, pieces=pieces and o == 2, stop=stop, stop_mask=wet, friction=friction)
        if M.lanczos_filter_pieces is not None:
            p, pf = M.lanczos_filter_pieces, M.lanczos_filter_piece_fields
            vr = lambda X: np.sqrt(np.mean(X[0][wet]**2 + X[1][wet]**2))
            print('   pieces of the second order (energy norm rel. to the state; rms velocity m/s): cross term %.3e %.2e, time derivative %.3e %.2e, friction %.3e %.2e (first order %.3e, second %.3e)'
                  % (p['cross'], vr(pf['cross']), p['time'], vr(pf['time']), p['friction'], vr(pf['friction']), p['first'], p['second']), flush=True)
            tk = [k for k in ('time_L', 'time_N', 'time_D', 'time_wind') if k in pf]
            names = dict(time_L='L X0', time_N='P N(X0)', time_D='D X0', time_wind='wind')
            print('   the time derivative by its sources: ' + ', '.join('%s %.3e %.2e' % (names[k], p[k], vr(pf[k])) for k in tk)
                  + ' (their sum against the piece: %.1e)' % p['time_sum_error'], flush=True)
            for k, X in pf.items():
                out.update({'piece_%s_u' % k: np.array(X[0]), 'piece_%s_v' % k: np.array(X[1])})
        if stop and M.lanczos_filter_order_used < o:
            print('order %d: not used, the fast tendency of the state with it is not smaller (%.3e against %.3e, energy norm of the state times f0); the orders end at %d, %.0f s'
                  % (o, M.lanczos_filter_fast[-1], M.lanczos_filter_fast[-2], o - 1, time.time() - t), flush=True)
            done = o - 1
            break
        if o >= 1:
            print('order %d: increment %.3e of the state (energy norm)%s' % (o, M.lanczos_filter_increments[-1],
                  ', fast tendency %.3e' % M.lanczos_filter_fast[-1] if M.lanczos_filter_fast else ''), flush=True)
        u, v, temp, salt, p_s = M.lanczos_filter_apply_TS(B)
        res = [rms(I(B[k]) - I(x))/max(rms(I(x)), 1e-30) for k, x in ((0, u0), (1, v0), (3, b0))]
        print('order %d: %.0f s, Lanczos steps %d, |X - Bal(X)|/|X| (u v b) %.3e %.3e %.3e, temp change rms %.3e K, blocked throughflow %.2e of the state'
              % (o, time.time() - t, M.lanczos_filter_its, *res, rms(I(temp) - I(M.temp)), M.lanczos_filter_phi_rms), flush=True)
        # the quality: the fast tendency of the balanced state against the state's, and the convergence of the orders
        t = time.time()
        q = M.lanczos_filter_quality(B, forcing=F)
        step = ''
        if o >= 1:
            d1 = np.sqrt(np.mean((I(B[0]) - prev[-1][0])[wet]**2 + (I(B[1]) - prev[-1][1])[wet]**2))
            step = ', change against order %d %.3e of the state' % (o - 1, d1/rms(np.hypot(I(u0), I(v0))))
            if o >= 2:
                d2 = np.sqrt(np.mean((prev[-1][0] - prev[-2][0])[wet]**2 + (prev[-1][1] - prev[-2][1])[wet]**2))
                step += ', ratio to the previous change %.2e' % (d1/max(d2, 1e-30))
        print('   quality: fast tendency %.3f of the state\'s (|r|/f %.2e against %.2e m/s per inertial period/2pi)%s, %.0f s'
              % (rms(q['field'])/rms(q['field_state']), rms(q['field']), rms(q['field_state']), step, time.time() - t), flush=True)
        prev.append((I(B[0]), I(B[1])))
        out.update({'u_bal%d' % o: np.array(I(u)), 'v_bal%d' % o: np.array(I(v)), 'temp_bal%d' % o: np.array(I(temp)),
                    'p_s_bal%d' % o: np.array(p_s)[h:-h, h:-h], 'fast%d' % o: q['field']})
        if o == 0:
            out['fast_state'] = q['field_state']
    if F is not None:
        out.update(taux=tx, tauy=ty, hml=hml, Fu=F[0], Fv=F[1])
        if relwind is not None:
            out.update(relwind)
    fn = opt.get('out', 'band_%d_%g_%g%s.npz' % (n, lon0, lat0, '_F' if F is not None else ''))
    np.savez(fn, **out)
    print('written %s' % fn, flush=True)
    if emit:
        from pyOM3.diagnostics.balance.window import emission
        periods = float(opt.get('periods', 4))
        sponge = int(opt.get('sponge', 8)); sedge = max(edge, sponge + 2)
        kw = dict(periods=periods, forcing=F, sponge=sponge, edge=sedge)
        t = time.time()
        # the states from `out` (copies): lanczos_filter_apply_TS returns the model's own
        # salt array, which the previous emission run has changed
        e = emission(M, out['u'], out['v'], out['temp'], out['salt'], out['p_s'], **kw)
        print('emission of the state %.3e (%.1f inertial periods%s, sponge %d cells, sampled beyond %d cells from the walls, %.0f s)'
              % (e, periods, ', steady low-pass wind' if F is not None else '', sponge, sedge, time.time() - t), flush=True)
        for o in range(done + 1):
            e = emission(M, out['u_bal%d' % o], out['v_bal%d' % o], out['temp_bal%d' % o], out['salt'], out['p_s_bal%d' % o], **kw)
            print('emission of the order %d %.3e' % (o, e), flush=True)
    return fn


if __name__ == '__main__':
    main(sys.argv[1:])
