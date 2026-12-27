# Four-level comparison of the approximation chain
#
#     :mr       full Maxey–Riley, released on the (adiabatic) slaved slow manifold
#     :naive    naïve Hamiltonian flow (B₁ = 0): v = A e^{z+i(x-t)} - i v_s
#     :reduced  collapsed ODE (slaved model), integrated in time
#     :delta    first order in δ, evaluated exactly (quadrature in φ, Lambert W₀ for R0, R)
#     :series   first order in δ from the order-P series (series.jl)
#
# Every method returns a sampled lab-frame path that stops when z first reaches `zend`.

const COMPARISON_LEVELS = (
    mr_naive      = (:mr, :naive, "Maxey–Riley vs naïve Hamiltonian (B₁ = 0)"),
    mr_reduced    = (:mr, :reduced, "Maxey–Riley vs collapsed ODE"),
    reduced_delta = (:reduced, :delta, "collapsed ODE vs first order in δ"),
    delta_series  = (:delta, :series, "first order in δ vs series"),
    mr_series     = (:mr, :series, "Maxey–Riley vs series (final approximation)"),
)

"Output folder of all comparison figures (paths, phase-average heatmaps, sweep CSV)."
const COMPARISON_FIGDIR = joinpath(@__DIR__, "..", "figures", "comparisons")

"Output folder of the panel figures that all use [`PANEL_CASES`](@ref)."
const PANEL_FIGDIR = joinpath(@__DIR__, "..", "figures", "panels")

const METHOD_LABELS = Dict(:mr => "Maxey–Riley", :naive => "naïve Hamiltonian", :reduced => "collapsed ODE",
                           :delta => "first order in δ", :series => "series")

"Truncate sampled (t, x, z) at the first downward crossing of `zend` (linear interpolation)."
function _cut(t, x, z, zend)
    i = findfirst(<=(zend), z)
    i === nothing && return (; t, x, z, ok=false)
    i == 1 && return (; t=t[1:1], x=x[1:1], z=z[1:1], ok=true)
    s = (z[i-1] - zend)/(z[i-1] - z[i])
    lerp(a) = a[i-1] + s*(a[i] - a[i-1])
    (; t=[t[1:i-1]; lerp(t)], x=[x[1:i-1]; lerp(x)], z=[z[1:i-1]; zend], ok=true)
end

_failed() = (; t=Float64[], x=Float64[], z=Float64[], ok=false)

"Stop at z = zend going down; abort if the particle leaves the water (z > zmax)."
_zcallbacks(zof, zend; zmax=2.0) = CallbackSet(
    ContinuousCallback((u, t, i) -> zof(u, t) - zend, nothing, terminate!),
    ContinuousCallback((u, t, i) -> zof(u, t) - zmax, terminate!, nothing))

"""
    method_path(p, method; X0=0.0, z0=0.0, zend=-5.0, P=16, dt=0.05) -> (; t, x, z, ok)

Lab-frame path of one method (`:mr`, `:reduced`, `:delta`, `:series`) released at wave-frame
position `(X0, z0)` at `t = 0` (Maxey–Riley on the slaved slow manifold), sampled every `dt`
in t (or φ) and stopped where `z` first reaches `zend`. `ok = false` if the particle left the
water, the integration failed, or the Lambert-W / series evaluation broke down.
"""
function method_path(p::Params, method::Symbol; X0=0.0, z0=0.0, zend=-5.0, P=16, dt=0.05)
    tmax = 3*(z0 - zend)/p.vz + 60
    if method in (:mr, :reduced, :naive)
        f = slaved_flow(p)
        if method == :naive
            A = amplitude(p)
            nai!(du, u, _, t) = (w = A*exp(u[2] + im*(u[1] - t)); du[1] = real(w); du[2] = imag(w) - p.vz)
            prob = ODEProblem(nai!, [X0, z0], (0.0, tmax))
        elseif method == :mr
            v = f(X0, z0)
            prob = ODEProblem(maxey_riley!, [X0, z0, 1 + v[1], v[2]], (0.0, tmax), p)
        else
            red!(du, u, _, t) = (w = f(u[1] - t, u[2]); du[1] = 1 + w[1]; du[2] = w[2])
            prob = ODEProblem(red!, [X0, z0], (0.0, tmax))
        end
        sol = solve(prob, Vern9(); abstol=1e-10, reltol=1e-10, maxiters=10^7,
                    callback=_zcallbacks((u, t) -> u[2], zend))
        ok = sol.retcode == ReturnCode.Terminated && sol.u[end][2] <= zend + 1e-6
        ts = [collect(0.0:dt:sol.t[end]); sol.t[end]]
        return (; t=ts, x=[sol(t)[1] for t in ts], z=[sol(t)[2] for t in ts], ok, sol)
    elseif method == :delta
        c = series_constants(p); vs = c.vs
        Ri = c.absA*exp(z0); φ0 = X0 + c.argA
        H0 = log(Ri) - vs*φ0 - Ri*cos(φ0)
        lR(H, φ) = H + vs*φ - lambertw0(-cos(φ)*exp(H + vs*φ))
        H1of(u, φ) = c.α*u[1] - c.β/2*(exp(2lR(H0, φ)) - Ri^2)
        zof(u, φ) = lR(H0 + c.δ*H1of(u, φ), φ) - log(c.absA)
        function delta!(du, u, _, φ)
            R0 = exp(lR(H0, φ)); T = R0*cos(φ); S = 1/(1 - T)
            H1 = c.α*u[1] - c.β/2*(R0^2 - Ri^2)
            du[1] = R0^2
            du[2] = -S + c.δ*(c.β*R0^2*S^2 - H1*T*S^3)
        end
        sol = try
            solve(ODEProblem(delta!, [0.0, 0.0], (φ0, φ0 - 1.3tmax)), Vern9(); abstol=1e-10,
                  reltol=1e-10, maxiters=10^7, callback=_zcallbacks(zof, zend))
        catch err
            err isa DomainError || rethrow()
            return _failed()
        end
        ok = sol.retcode == ReturnCode.Terminated
        φs = [collect(φ0:-dt:sol.t[end]); sol.t[end]]
        us = [sol(φ) for φ in φs]
        z = try
            [zof(u, φ) for (u, φ) in zip(us, φs)]
        catch err
            err isa DomainError || rethrow()
            return _failed()
        end
        ok = ok && z[end] <= zend + 1e-6
        return (; t=[u[2] for u in us], x=[φ - c.argA + u[2] for (u, φ) in zip(us, φs)], z, ok)
    elseif method == :series
        sp = try
            series_path(p, P; X0, z0, tend=tmax, n=ceil(Int, 1.2tmax/dt))
        catch err
            err isa DomainError || rethrow()
            return _failed()
        end
        all(isfinite, sp.z) || return _failed()
        return _cut(sp.t, sp.x, sp.z, zend)
    end
    throw(ArgumentError("method must be :mr, :naive, :reduced, :delta or :series"))
end

"Linear interpolation of a sampled path at time t (assumes increasing `path.t`)."
function _interp(path, t)
    i = searchsortedlast(path.t, t)
    i < 1 && return (path.x[1], path.z[1])
    i >= length(path.t) && return (path.x[end], path.z[end])
    s = (t - path.t[i])/(path.t[i+1] - path.t[i])
    (path.x[i] + s*(path.x[i+1] - path.x[i]), path.z[i] + s*(path.z[i+1] - path.z[i]))
end

"Λ = |α| μ(φ0)²/v_s: accumulated first-order drift of H (the first neglected term is ≈ (Λ/2)²)."
series_lambda(p::Params; X0=0.0, z0=0.0) = abs(series_constants(p).α)*series_mu0(p; X0, z0)^2/p.vz

"Regular release cases `(p, X0, z0)`, spread over the parameter ranges."
const COMPARISON_CASES = [
    (Params(St=0.05, eps=0.20, b=0.9,  vz=0.05),  0.0, 0.0),
    (Params(St=0.2,  eps=0.30, b=0.7,  vz=0.02),  0.0, 0.0),
    (Params(St=0.5,  eps=0.33, b=0.9,  vz=0.05),  0.0, 0.0),
    (Params(St=1.0,  eps=0.20, b=0.5,  vz=0.10),  0.0, 0.0),
    (Params(St=1.0,  eps=0.40, b=0.8,  vz=0.01),  0.0, 0.0),
    (Params(St=2.0,  eps=0.25, b=0.6,  vz=0.05),  0.0, 0.0),
    (Params(St=0.1,  eps=0.45, b=0.95, vz=0.20),  0.0, 0.0),
    (Params(St=2.0,  eps=0.15, b=0.9,  vz=0.005), 0.0, 0.0),
]

"""Stress releases `(p, X0, z0)` where some step of the chain fails: large St at b = 0.5
(slaving), Λ ≫ 1 (δ expansion), e·μ(φ0) > 1 (series)."""
const COMPARISON_STRESS_CASES = [
    (Params(St=1.0, eps=0.25, b=0.5,  vz=0.01), π,    0.0),
    (Params(St=0.3, eps=0.25, b=0.75, vz=0.01), π,    0.0),
    (Params(St=0.1, eps=0.40, b=0.5,  vz=0.2),  5π/4, 0.0),
    (Params(St=1.0, eps=0.40, b=0.5,  vz=0.05), 3π/4, 0.0),
]

"""The one release list used by every panel figure (comparison paths, series paths, slow
manifold comparison, B₁ distance), so panel k shows the same `(p, X0, z0)` in all of them."""
const PANEL_CASES = [COMPARISON_CASES; COMPARISON_STRESS_CASES]

"Panel styling: boxed frame; red border and pink backdrop when `bad`."
_bad_style(bad) = (framestyle=:box, foreground_color_border=bad ? :red : :black,
                   background_color_inside=bad ? RGB(1.0, 0.93, 0.93) : :white)

# ---- LaTeX label helpers (GR renders `$…$` with mathtext; lines are joined by "\n")
"Number as LaTeX: 2 significant digits, `a\\times10^{e}` outside 1e-3…1e3, `--` for NaN."
function _lnum(x; d=2)
    isnan(x) && return "\\mathrm{--}"
    x == 0 && return "0"
    e = floor(Int, log10(abs(x)))
    -3 <= e <= 3 && return string(round(x, sigdigits=d))
    m = round(x/10.0^e, sigdigits=d)
    m == 1 ? "10^{$e}" : "$(m)\\times10^{$e}"
end
"Upright text inside math mode (spaces kept)."
_lrm(s) = "\\mathrm{" * replace(s, " " => "\\ ") * "}"
"Multi-line LaTeX label from raw math lines."
_lt(lines...) = join(("\$" * l * "\$" for l in lines), "\n")
"Release `(p, X0)` as one LaTeX line."
_case_ltx(p, X0=0.0) = "\\mathrm{St}=$(p.St),\\ \\epsilon=$(p.eps),\\ b=$(p.b),\\ v_s=$(p.vz)" *
                       (X0 == 0 ? "" : ",\\ X_0=$(_lnum(X0))")
"Definition of the relative error symbol, for figure titles."
const ERR_DEF = "\\mathcal{E}=∣\\Delta x_{\\mathrm{end}}∣/∣x_{\\mathrm{end}}-X_0∣"   # ∣ (U+2223): GR spaces ASCII | badly

"""Relative error of the final displacement: `|x_B - x_A| / |x_A - X0|` (A = reference)."""
rel_xerr(xA, xB, X0) = abs(xB - xA)/abs(xA - X0)

"""
    comparison_paths_figure(level; cases=PANEL_CASES, zend=-5.0, P=16, outdir=PANEL_FIGDIR)

One comparison of the chain (`level` ∈ `keys(COMPARISON_LEVELS)`: `:mr_reduced`,
`:reduced_delta`, `:delta_series`, `:mr_series`): the `(x, z)` paths of both methods for each
release in `cases`, down to `z = zend`. Titles give the relative error of the final
displacement `|Δx_end|/|x_end - X0|` (reference = first method), plus `Λ²` (levels with the δ
expansion, `Λ = |α| μ(φ0)²/v_s`) and/or `e·μ(φ0)` (levels with the series). Red backdrop:
relative error > 10 % or the approximation failed. Axes are fitted to the reference path.
Writes `<outdir>/comparison_paths_<level>.svg`.
"""
function comparison_paths_figure(level::Symbol; cases=PANEL_CASES, zend=-5.0, P=16,
                                 outdir=PANEL_FIGDIR)
    ma, mb, name = COMPARISON_LEVELS[level]
    hasseries = mb == :series
    lab(m) = m == :series ? _lt("\\mathrm{series},\\ P=$P") : _lt(_lrm(METHOD_LABELS[m]))
    plts = []
    for (j, (p, X0, z0)) in enumerate(cases)
        A = method_path(p, ma; X0, z0, zend, P, dt=0.02)
        B = method_path(p, mb; X0, z0, zend, P, dt=0.02)
        Λ = series_lambda(p; X0, z0); eμ = ℯ*series_mu0(p; X0, z0)
        r2(x) = round(x, sigdigits=2)
        rel = A.ok && B.ok ? rel_xerr(A.x[end], B.x[end], X0) : NaN
        lΛ = "\\Lambda^2=$(_lnum(Λ^2)),\\ "; lμ = "e\\mu(\\phi_0)=$(_lnum(eμ)),\\ "
        diag = level in (:mr_reduced, :mr_naive) ? "" : level == :reduced_delta ? lΛ :
               level == :delta_series ? lμ : lΛ * lμ
        ttl = _lt(_case_ltx(p, X0), diag * "\\mathcal{E}=$(_lnum(rel))")
        bad = !(rel <= 0.05)
        a = plot(xlabel=L"x", ylabel=L"z", title=ttl, titlefontsize=10,
                 legend=j == 1 ? :bottomleft : false, legendfontsize=8; _bad_style(bad)...)
        isempty(A.t) || plot!(a, A.x, A.z, color=:black, lw=2.2, label=lab(ma))
        isempty(B.t) || plot!(a, B.x, B.z, color=:darkorange, lw=1.0, label=lab(mb))
        if !isempty(A.t)    # fit axes to the reference path
            xr = extrema(A.x); w = max(xr[2] - xr[1], 0.1)
            xlims!(a, xr[1] - 0.25w, xr[2] + 0.25w); ylims!(a, zend - 0.3, max(maximum(A.z), z0) + 0.4)
        end
        if !A.ok
            annotate!(a, mean(xlims(a)), zend/2, text(_lt(_lrm("$(METHOD_LABELS[ma]) left the water")), 9, :red))
        elseif !B.ok
            annotate!(a, mean(xlims(a)), zend/2, text(_lt(_lrm("$(METHOD_LABELS[mb]) failed")), 9, :red))
        elseif !(xlims(a)[1] <= B.x[end] <= xlims(a)[2])
            annotate!(a, mean(xlims(a)), zend/2,
                      text(_lt(_lrm("$(METHOD_LABELS[mb]) leaves the panel,"),
                               _lrm("ends at ") * "x=$(_lnum(B.x[end]; d=3))"), 9, :red))
        end
        push!(plts, a)
    end
    nr = cld(length(plts), 4)
    title = hasseries ? _lrm("$name, truncated at order ") * "P=$P" : _lrm(name)
    plt = plot(plts..., layout=(nr, 4), size=(1600, 400nr), left_margin=6Plots.mm,
               bottom_margin=5Plots.mm,
               plot_title=_lt(title * "\\qquad ($ERR_DEF;\\ " * _lrm("red: ") * "\\mathcal{E}>5\\%\\ " *
                              _lrm("or failed") * ")"),
               plot_titlefontsize=14)
    mkpath(outdir)
    fn = joinpath(outdir, "comparison_paths_$(level).svg")
    savefig(plt, fn); println("saved ", fn)
    return plt
end

# ------------------------------------------------------------------ phase averages
"""
    phase_average_sweep(; Sts, epss, bs, vss, nphase=16, z0=0.0, zend=-7.0, P=16)
        -> NamedTuple

Final horizontal displacement `x_end - X0` (at the first time `z = zend`) of every method, for
every `(b, v_s, St, ε)` on the grid and `nphase` release phases `X0 = 2πk/nphase` at depth
`z0`. Returns `(; Sts, epss, bs, vss, X0s, D, Λ, eμ)` with `D[ib, iv, iS, ie, m, k]`
(`m` indexes `(:mr, :reduced, :delta, :series)`, NaN = failed), and the phase-maxima of
`Λ = |α| μ(φ0)²/v_s` and `e·μ(φ0)`. Threaded over the grid (start Julia with `-t auto`).
"""
function phase_average_sweep(; Sts=10 .^ range(-2, log10(2), length=10),
                             epss=range(0.1, 0.5, length=9), bs=(0.5, 0.75, 0.95),
                             vss=(0.01, 0.05, 0.2), nphase=16, z0=0.0, zend=-7.0, P=16)
    methods = (:mr, :reduced, :delta, :series)
    X0s = [2π*k/nphase for k in 0:nphase-1]
    D = fill(NaN, length(bs), length(vss), length(Sts), length(epss), length(methods), nphase)
    Λ = fill(NaN, length(bs), length(vss), length(Sts), length(epss))
    eμ = similar(Λ)
    jobs = vec(collect(Iterators.product(eachindex(bs), eachindex(vss), eachindex(Sts),
                                         eachindex(epss))))
    done = Threads.Atomic{Int}(0)
    Threads.@threads for (ib, iv, iS, ie) in jobs
        p = Params(St=Sts[iS], eps=epss[ie], b=bs[ib], vz=vss[iv])
        Λ[ib, iv, iS, ie] = maximum(series_lambda(p; X0, z0) for X0 in X0s)
        eμ[ib, iv, iS, ie] = maximum(ℯ*series_mu0(p; X0, z0) for X0 in X0s)
        for (k, X0) in enumerate(X0s), (m, meth) in enumerate(methods)
            path = method_path(p, meth; X0, z0, zend, P, dt=0.05)
            path.ok && (D[ib, iv, iS, ie, m, k] = path.x[end] - X0)
        end
        n = Threads.atomic_add!(done, 1) + 1
        n % 20 == 0 && println("  sweep: $n / $(length(jobs)) parameter points")
    end
    (; Sts=collect(Sts), epss=collect(epss), bs=collect(bs), vss=collect(vss), X0s, D, Λ, eμ,
     methods, z0, zend, P)
end

"Write the phase means/stds of a sweep to a CSV file."
function write_sweep_csv(res, fn)
    open(fn, "w") do io
        println(io, "b,vS,St,eps,Lambda_max,emu_max,",
                join(["mean_$m,std_$m" for m in res.methods], ","))
        for ib in eachindex(res.bs), iv in eachindex(res.vss), iS in eachindex(res.Sts),
            ie in eachindex(res.epss)
            st = [(mean(res.D[ib, iv, iS, ie, m, :]), std(res.D[ib, iv, iS, ie, m, :]))
                  for m in eachindex(res.methods)]
            println(io, join([res.bs[ib], res.vss[iv], res.Sts[iS], res.epss[ie],
                              res.Λ[ib, iv, iS, ie], res.eμ[ib, iv, iS, ie],
                              (x for s in st for x in s)...], ","))
        end
    end
    println("saved ", fn)
end

"Cell edges of a heatmap with cell centres `c` (midpoints, extended at the ends)."
function _cell_edges(c)
    m = (c[1:end-1] .+ c[2:end]) ./ 2
    [2c[1] - m[1]; m; 2c[end] - m[end]]
end

"""Staircase boundary (along heatmap cell edges) between cells with `V < thr` and `V ≥ thr`;
`V[iy, ix]`. Returns x, y vectors with NaN breaks, for `plot!`."""
function _threshold_edges(xs, ys, V, thr)
    ex = _cell_edges(xs); ey = _cell_edges(ys); X = Float64[]; Y = Float64[]
    above(i, j) = isfinite(V[i, j]) && V[i, j] >= thr
    for i in axes(V, 1), j in axes(V, 2)
        if j < size(V, 2) && above(i, j) != above(i, j + 1) && isfinite(V[i, j]) && isfinite(V[i, j+1])
            append!(X, (ex[j+1], ex[j+1], NaN)); append!(Y, (ey[i], ey[i+1], NaN))
        end
        if i < size(V, 1) && above(i, j) != above(i + 1, j) && isfinite(V[i, j]) && isfinite(V[i+1, j])
            append!(X, (ex[j], ex[j+1], NaN)); append!(Y, (ey[i+1], ey[i+1], NaN))
        end
    end
    X, Y
end

"""
    phase_average_heatmaps(res; outdir=COMPARISON_FIGDIR)

For each comparison level, one figure with a heatmap per `(b, v_s)` of
`log₁₀ |⟨Δx_end⟩_A - ⟨Δx_end⟩_B| / |⟨Δx_end⟩_A|` (relative error) over `(log₁₀ St, ε)`, where `⟨·⟩` averages the final
horizontal displacement over the release phases for which *both* methods reached `zend`.
Cells with a dot: at least one phase failed in A or B (for Maxey–Riley and the collapsed ODE
this is the particle leaving the water, z > 2); grey: no common phase. Overlays (staircase
lines along cell edges) of the phase-maximum `Λ² = (|α| μ(φ0)²/v_s)²` (white: dotted 0.01, solid 1)
and of `e·μ(φ0) = 1` (red dashed). Writes `figures/phase_average_<level>.svg`.
"""
function phase_average_heatmaps(res; outdir=COMPARISON_FIGDIR)
    lS = log10.(res.Sts)
    midx = Dict(m => i for (i, m) in enumerate(res.methods))
    grid(f) = [f(ie, iS) for ie in eachindex(res.epss), iS in eachindex(res.Sts)]
    mkpath(outdir)
    for (level, (ma, mb, name)) in pairs(COMPARISON_LEVELS)
        (haskey(midx, ma) && haskey(midx, mb)) || continue
        plts = []
        for ib in eachindex(res.bs), iv in eachindex(res.vss)
            DA(ie, iS) = res.D[ib, iv, iS, ie, midx[ma], :]
            DB(ie, iS) = res.D[ib, iv, iS, ie, midx[mb], :]
            both(ie, iS) = isfinite.(DA(ie, iS)) .& isfinite.(DB(ie, iS))
            E = grid() do ie, iS
                k = both(ie, iS)
                any(k) || return NaN
                mA = mean(DA(ie, iS)[k])
                e = log10(abs(mA - mean(DB(ie, iS)[k]))/abs(mA))   # relative to the mean drift
                isfinite(e) ? e : -16.0
            end
            a = heatmap(lS, res.epss, E; c=:viridis, clims=(-6, 0),
                        xlabel=L"\log_{10}\,\mathrm{St}", ylabel=L"\epsilon",
                        title=_lt("b=$(res.bs[ib]),\\ v_s=$(res.vss[iv])"), titlefontsize=10,
                        background_color_inside=RGB(0.75, 0.75, 0.75),
                        colorbar_title=_lt("\\log_{10}\\mathcal{E}"), legend=false, colorbar=true)
            fail = [(lS[iS], res.epss[ie]) for ie in eachindex(res.epss), iS in eachindex(res.Sts)
                    if any(both(ie, iS)) && !all(both(ie, iS))]
            isempty(fail) || scatter!(a, first.(fail), last.(fail); m=:circle, ms=2.5,
                                      mc=:white, msc=:black, msw=0.5)
            if level in (:reduced_delta, :mr_series)
                L = grid((ie, iS) -> res.Λ[ib, iv, iS, ie]^2)
                for (thr, ls) in ((0.01, :dot), (1.0, :solid))
                    X, Y = _threshold_edges(lS, res.epss, L, thr)
                    plot!(a, X, Y; c=:white, lw=2, ls)
                end
            end
            if level in (:delta_series, :mr_series)
                M = grid((ie, iS) -> res.eμ[ib, iv, iS, ie])
                X, Y = _threshold_edges(lS, res.epss, M, 1.0)
                plot!(a, X, Y; c=:red, lw=2, ls=:dash)
            end
            push!(plts, a)
        end
        lnote = _lrm("white: ") * "\\Lambda^2=0.01\\ " * _lrm("(dotted), 1 (solid), ") *
                "\\Lambda=|\\alpha|\\max_{X_0}\\mu(\\phi_0)^2/v_s"
        mnote = _lrm("red dashed: ") * "\\max_{X_0}e\\mu(\\phi_0)=1"
        note = level in (:mr_reduced, :mr_naive) ? "" : level == :reduced_delta ? lnote :
               level == :delta_series ? mnote : lnote * ";\\ " * mnote
        plt = plot(plts..., layout=(length(res.bs), length(res.vss)),
                   size=(520length(res.vss), 400length(res.bs)), left_margin=5Plots.mm,
                   bottom_margin=4Plots.mm, top_margin=3Plots.mm,
                   plot_title=_lt(_lrm("$name: phase-averaged final displacement, ") *
                                  "z_0=$(res.z0),\\ $(length(res.X0s))\\ " *
                                  _lrm("phases (dot: some phases left the water or failed, mean over the rest)"),
                                  ERR_DEF * (isempty(note) ? "" : ";\\ " * note)),
                   plot_titlefontsize=10)
        fn = joinpath(outdir, "phase_average_$(level).svg")
        savefig(plt, fn); println("saved ", fn)
    end
end

"""
    make_comparison_figures(; outdir=COMPARISON_FIGDIR, sweep_kwargs...)

All four comparison levels: path panels (`comparison_paths_<level>.svg`), the phase-averaged
sweep (`phase_average_sweep.csv`) and its heatmaps (`phase_average_<level>.svg`). Run with
`julia -t auto` so the sweep is threaded. Returns the sweep result.
"""
function make_comparison_figures(; outdir=COMPARISON_FIGDIR, sweep_kwargs...)
    for level in keys(COMPARISON_LEVELS)
        comparison_paths_figure(level)
    end
    res = phase_average_sweep(; sweep_kwargs...)
    mkpath(outdir)
    write_sweep_csv(res, joinpath(outdir, "phase_average_sweep.csv"))
    phase_average_heatmaps(res; outdir)
    res
end

"""
    b_magnitude_figure(; cases=PANEL_CASES, zend=-5.0, outdir=PANEL_FIGDIR)

`|B₁(t)|` and `|B₃(t)|` along full Maxey–Riley (released on the slaved slow manifold), down to
`z = zend`, one panel per release. This is the heuristic behind the naïve Hamiltonian
(`B₁ ≪ B₃`). Titles give `max_t |B₁|/|B₃|`; colours as in the comparison figures
(black = |B₃|, orange = |B₁|). Writes `<outdir>/b_magnitudes.svg`.
"""
function b_magnitude_figure(; cases=PANEL_CASES, zend=-5.0, outdir=PANEL_FIGDIR)
    plts = []
    for (j, (p, X0, z0)) in enumerate(cases)
        path = method_path(p, :mr; X0, z0, zend, dt=0.02)
        sol = path.sol
        ts = path.t
        bc = [b_coordinates(p, sol(t)..., t) for t in ts]
        b1 = [max(abs(c.B1), 1e-16) for c in bc]; b3 = [abs(c.B3) for c in bc]
        ratio = maximum(b1 ./ b3)
        r2(x) = round(x, sigdigits=2)
        ttl = _lt(_case_ltx(p, X0), "\\max_t\\dfrac{∣B_1∣}{∣B_3∣}=$(_lnum(ratio))")
        a = plot(xlabel=L"t", ylabel=_lt("∣B_j∣"), yscale=:log10, title=ttl, titlefontsize=10,
                 legend=j == 1 ? :bottomleft : false, legendfontsize=8; _bad_style(false)...)
        plot!(a, ts, b3, color=:black, lw=2.2, label=_lt("∣B_3∣"))
        plot!(a, ts, b1, color=:darkorange, lw=1.0, label=_lt("∣B_1∣"))
        path.ok || annotate!(a, mean(xlims(a)), sqrt(prod(ylims(a))), text(_lt(_lrm("Maxey–Riley left the water")), 9, :black))
        push!(plts, a)
    end
    nr = cld(length(plts), 4)
    plt = plot(plts..., layout=(nr, 4), size=(1600, 400nr), left_margin=6Plots.mm,
               bottom_margin=5Plots.mm,
               plot_title=_lt("∣B_1∣,\\ ∣B_3∣\\ " * _lrm("along Maxey–Riley (released on the slow manifold)")),
               plot_titlefontsize=14)
    mkpath(outdir)
    fn = joinpath(outdir, "b_magnitudes.svg")
    savefig(plt, fn); println("saved ", fn)
    return plt
end
