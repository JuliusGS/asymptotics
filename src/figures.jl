# Figure-makers: one function per figure, all exported and callable directly after
# `using MSA` alone. These call `savefig`/`mkpath` (side effects when CALLED), but define
# nothing that runs when the module LOADS — that's the only "no side effects" rule.

"Filename suffix `St..._eps..._b..._vz...` encoding all run parameters."
figure_suffix(p::Params) = "St$(p.St)_eps$(p.eps)_b$(p.b)_vz$(round(p.vz, digits=4))"

const DEFAULT_FIGDIR = joinpath(@__DIR__, "..", "figures")

"""
    mr_fs_isobar_figure(p::Params; N=3000, tend=5/p.vz, prefix="mr_fs_isobar", outdir=...)

Lab-frame trajectory comparison in the decoupled setting, all released from
`(x,z) = (0,0)`: the isobar of the slow-manifold Hamiltonian, full Maxey-Riley from
rest, full Maxey-Riley from fluid velocity, and fluid+settling. Saves an SVG into
`outdir` named with all of `p`'s parameters.
"""
function mr_fs_isobar_figure(p::Params; N=3000, tend=nothing, prefix="mr_fs_isobar",
                             outdir=DEFAULT_FIGDIR, showfluidandsettling=true)
    T = tend === nothing ? 5/p.vz : tend
    sol4(u0) = solve(ODEProblem(maxey_riley!, u0, (0.0, T), p),
                     abstol=1e-9, reltol=1e-9, saveat=0.05, dense=false, maxiters=1e8)
    mr_rest  = sol4([0.0, 0.0, 0.0, 0.0])       # M-R from rest
    mr_fluid = sol4([0.0, 0.0, p.eps, 0.0])     # M-R at fluid velocity (ε u at the origin)
    fs = solve(ODEProblem(fluid_settling!, [0.0, 0.0], (0.0, T), p),
               abstol=1e-9, reltol=1e-9, saveat=0.05, dense=false)
    rec = recover_xzt(p; X0=0.0, z0=0.0, Xspan=T, N=N)   # isobar -> (x, z)
    plt = plot(rec.x, rec.z, label="isobar (simplified Hamiltonian)", lw=2.5, color=:blue,
               xlabel="x", ylabel="z", size=(1000, 650), legend=:bottomright)
    plot!(plt, [u[1] for u in mr_rest.u],  [u[2] for u in mr_rest.u],
          label="M-R (from rest)", lw=2, color=:red)
    plot!(plt, [u[1] for u in mr_fluid.u], [u[2] for u in mr_fluid.u],
          label="M-R (from fluid velocity)", lw=2, color=:seagreen)
    if showfluidandsettling
        plot!(plt, [u[1] for u in fs.u], [u[2] for u in fs.u],
              label="fluid + settling", lw=2, ls=:dash, color=:purple)
    end
    mkpath(outdir)
    fn = joinpath(outdir, "$(prefix)_$(figure_suffix(p)).svg")
    savefig(plt, fn)
    println("saved ", fn, "   A = ", round(amplitude(p), digits=5))
    return plt
end

"""
    compare_full_fs_ham(p::Params; X0=0.0, z0=0.0, N=5000, outdir=...)

Full Maxey-Riley (released ON the slow manifold) vs. the isobar reconstruction and
fluid+settling. All three use a single, consistent `vz`, so isobar and full M-R agree
to solver tolerance (unlike the old `code/fixed_xzt.jl`, which mixed conventions).
"""
function compare_full_fs_ham(p::Params; X0=0.0, z0=0.0, N=5000, outdir=DEFAULT_FIGDIR, showfluidandsettling=true)
    A = amplitude(p)
    T = 5/p.vz
    # full Maxey-Riley, released exactly on the slow manifold: v = A·E - i·vz at (X0,z0)
    E0 = exp(z0 + im*X0)
    u0 = [X0, z0, real(A*E0), imag(A*E0) - p.vz]
    mr = solve(ODEProblem(maxey_riley!, u0, (0.0, T), p),
               abstol=1e-10, reltol=1e-10, dtmax=0.01, maxiters=1e9)
    fs = solve(ODEProblem(fluid_settling!, [X0, z0], (0.0, T), p),
               abstol=1e-10, reltol=1e-10, dtmax=0.01)
    rec = recover_xzt(p; X0=X0, z0=z0, Xspan=T, N=N)
    plt = plot(rec.x, rec.z, label="Naïve Hamiltonian", lw=2, color=:blue,
               xlabel=L"x", ylabel=L"z", size=(1000, 640),
               title = latexstring("\\mathrm{St}=$(p.St),\\; b=$(p.b),\\; v_s=$(p.vz)"))
    plot!(plt, [mr(s)[1] for s in mr.t], [mr(s)[2] for s in mr.t],
          label="Maxey—Riley", lw=3, color=:orange, alpha=0.6)
    if showfluidandsettling
        plot!(plt, [fs(s)[1] for s in fs.t], [fs(s)[2] for s in fs.t],
              label="fluid + settling", lw=2, ls=:dash, color=:purple)
    end
    mkpath(outdir)
    fn = joinpath(outdir, "compare_full_fs_ham_$(figure_suffix(p)).svg")
    savefig(plt, fn)
    println("endpoints:  isobar x=$(round(rec.x[end],digits=4)) z=$(round(rec.z[end],digits=3)) | ",
            "MR x=$(round(mr(T)[1],digits=4)) z=$(round(mr(T)[2],digits=3)) | ",
            "fs x=$(round(fs(T)[1],digits=4)) z=$(round(fs(T)[2],digits=3))")
    println("saved ", fn)
    return plt
end

"""
    b3_contours(p::Params; n=100, outdir=...)

`H̄(B₃)` over the complex `B₃`-plane — Cartesian and polar grids, real and imaginary
parts (4 SVGs).
"""
function b3_contours(p::Params; n=100, outdir=DEFAULT_FIGDIR)
    Hbar = hamiltonian_B3(p)
    mkpath(outdir)
    x = range(-10, 10, length=n); y = range(-10, 10, length=n)
    for (part, f) in (("real", real), ("imag", imag))
        Z = @. f(Hbar(x' + im*y))
        contour(x, y, Z, fill=true, xlabel=L"\Re(B_3)", ylabel=L"\Im(B_3)",
                colorbar_title=part == "real" ? L"\Re(H)" : L"\Im(H)")
        savefig(joinpath(outdir, "contour_of_$(part)_hamiltonian_$(figure_suffix(p)).svg"))
    end
    r = range(0, 10, length=n); ang = range(-pi, pi, length=n)
    for (part, f) in (("real", real), ("imag", imag))
        Z = @. f(Hbar(r' * exp(im*ang)))
        contour(r, ang, Z, fill=true, xlabel=L"r(B_3)", ylabel=L"\arg(B_3)",
                colorbar_title=part == "real" ? L"\Re(H)" : L"\Im(H)")
        savefig(joinpath(outdir, "polar_contour_of_$(part)_hamiltonian_$(figure_suffix(p)).svg"))
    end
end

"""
    xz_contours(p::Params; xlim=(0,20pi), zlim=(-5,2), n=500, outdir=...)

`H(X, z)` in wave-frame coordinates; its level curves are the isobars.
"""
function xz_contours(p::Params; xlim=(0, 20pi), zlim=(-5, 2), n=500, outdir=DEFAULT_FIGDIR)
    H = hamiltonian(p)
    X = range(xlim[1], xlim[2], length=n); z = range(zlim[1], zlim[2], length=n)
    Hgrid = [H(x, zz) for zz in z, x in X]
    contour(X, z, Hgrid, fill=true, levels=30, xlabel=L"X = x-t", ylabel=L"z",
            colorbar_title=L"H(X,z)")
    mkpath(outdir)
    savefig(joinpath(outdir, "hamiltonian_XZ_$(figure_suffix(p)).svg"))
end

"""
    sigma_omega_contours(p::Params; lim=500.0, n=100, outdir=...)

`H(σ, ω)` via the collapse-onto-slow-eigenspace map (2 SVGs).
"""
function sigma_omega_contours(p::Params; lim=500.0, n=100, outdir=DEFAULT_FIGDIR)
    Ht = ham_trafo(p)
    mkpath(outdir)
    s = range(-lim, lim, length=n); o = range(-lim, lim, length=n)
    for (part, f) in (("real", real), ("imag", imag))
        Z = @. f(Ht(s', o))
        contour(s, o, Z, fill=true, xlabel=L"\sigma", ylabel=L"\omega",
                colorbar_title=part == "real" ? L"\Re(H)" : L"\Im(H)")
        savefig(joinpath(outdir, "sigma_omega_contour_of_$(part)_hamiltonian_$(figure_suffix(p)).svg"))
    end
end

"""
    sigma_omega_recovery_figure(p::Params; u0=[0,0,0.33,0], tspan=(0,200), outdir=...)

Recover the lab-frame trajectory from the reduced `(σ, ω)` system, and overlay the
recovery after collapsing `(σ, ω)` onto the 2-D slow eigenspace — the two should barely
differ (`B₁, B₂ ≈ 0`).
"""
function sigma_omega_recovery_figure(p::Params; u0=[0.0, 0.0, 0.33, 0.0], tspan=(0.0, 200.0),
                                     outdir=DEFAULT_FIGDIR)
    so = sigma_omega_solution(p, u0, tspan)
    full = recover_xz_from_sigma_omega(p, so.sigma, so.omega, u0[1:2], tspan)

    sig_s, om_s = collapse_sigma_omega(p, so.sigma, so.omega)
    simpl = recover_xz_from_sigma_omega(p, sig_s, om_s, u0[1:2], tspan)

    plt = plot([full(t)[1] for t in full.t], [full(t)[2] for t in full.t],
               label="full (σ,ω) solution", lw=2, xlabel=L"x", ylabel=L"z", size=(1000, 640),
               title="St=$(p.St), b=$(p.b), vz=$(round(p.vz,digits=4))")
    plot!(plt, [simpl(t)[1] for t in simpl.t], [simpl(t)[2] for t in simpl.t],
          label="recovered after 2-D eigenspace projection", lw=2, ls=:dash)

    mkpath(outdir)
    fn = joinpath(outdir, "sigma_omega_recovery_$(figure_suffix(p)).svg")
    savefig(plt, fn)
    ts = range(tspan[1], min(last(full.t), last(simpl.t)), length=500)
    dmax = maximum(hypot(full(t)[1]-simpl(t)[1], full(t)[2]-simpl(t)[2]) for t in ts)
    println("max |full − projected| over path = ", dmax)
    println("saved ", fn)
    return plt
end

"""
    st_accuracy_figure(; n_pts=10, St_lo=0.01, St_hi=1.0, tend=200.0, eps=0.33, b=0.9, outdir=...)

Accuracy vs `St`: grade the slow-manifold approximation and the fluid+settling
reference against full Maxey-Riley with the double-averaging metric
([`path_distance_var`](@ref)). `θ = 1-b` held fixed, so `vz = St(1-b)` scales with `St`.
"""
function st_accuracy_figure(; n_pts=10, St_lo=0.01, St_hi=1.0, tend=200.0, eps=0.33, b=0.9,
                            outdir=DEFAULT_FIGDIR)
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n_pts)
    e_slow  = fill(NaN, n_pts)
    e_fluid = fill(NaN, n_pts)
    u0_full = [0.0, 0.0, 0.33, 0.0]      # release at fluid velocity
    for (i, Sti) in enumerate(Sts)
        p = Params(St=Sti, eps=eps, b=b, vz=Sti*(1 - b))
        tspan = (0.0, tend)
        try
            e_slow[i]  = path_distance_var(p, maxey_riley!, u0_full, slow_manifold_xz!, [0.0, 0.0], tspan)
        catch err
            println("  slow  St=$(round(Sti,digits=4)) failed: $err")
        end
        try
            e_fluid[i] = path_distance_var(p, maxey_riley!, u0_full, fluid_settling!, [0.0, 0.0], tspan)
        catch err
            println("  fluid St=$(round(Sti,digits=4)) failed: $err")
        end
        println("St=$(round(Sti,digits=4))   slow=$(e_slow[i])   fluid=$(e_fluid[i])")
    end

    plot(Sts, e_slow; xscale=:log10, yscale=:log10, marker=:circle, lw=2,
         label="slow manifold (B₁,₂=0)", xlabel=L"\mathrm{St}",
         ylabel="rel. double-avg error", legend=:topleft)
    plot!(Sts, e_fluid; marker=:diamond, lw=2, ls=:dash, label="fluid + settling")
    mkpath(outdir)
    fn = joinpath(outdir, "st_accuracy_comparison_eps$(eps)_b$(b).svg")
    savefig(fn)
    println("saved ", fn)
    return Sts, e_slow, e_fluid
end

"""
    final_advection_vs_st_figure(; St_lo=0.01, St_hi=1.0, n=200, eps=0.33, b=0.5, vz=0.05,
                                 outdir=DEFAULT_FIGDIR) -> (Sts, d)

The slow-manifold model's final advection distance ([`final_advection_distance`](@ref))
as a function of Stokes number, with `eps`, `b`, `vz` held fixed (St varied *only*). `St`
is log-spaced over `[St_lo, St_hi]`. The dashed line is the `b = 1` inertialess baseline
(`A = ε`), so the gap between the curves is the inertial correction at each St.
"""
function final_advection_vs_st_figure(; St_lo=0.01, St_hi=1.0, n=200, eps=0.33, b=0.5, vz=0.05,
                                      outdir=DEFAULT_FIGDIR)
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n)
    d      = [final_advection_distance(Params(St=St, eps=eps, b=b,   vz=vz)) for St in Sts]
    d_iner = [final_advection_distance(Params(St=St, eps=eps, b=1.0, vz=vz)) for St in Sts]
    plot(Sts, d; xscale=:log10, lw=2.5, color=:blue, label="b = $b",
         xlabel=L"\mathrm{St}", ylabel="final advection distance",
         title="ε=$eps, b=$b, vz=$vz", legend=:best)
    plot!(Sts, d_iner; lw=2, ls=:dash, color=:black, label="b = 1 (inertialess)")
    mkpath(outdir)
    fn = joinpath(outdir, "final_advection_vs_St_eps$(eps)_b$(b)_vz$(round(vz, digits=4)).svg")
    savefig(fn)
    println("saved ", fn)
    return Sts, d
end

"""
    final_advection_correction_order_figure(; St_lo=1e-3, St_hi=0.3, n=150,
        eps=0.33, b=0.5, vz=0.05, full_mr=true, n_mr=14, outdir=DEFAULT_FIGDIR)

Order-in-St diagnostic for the inertial correction `Δ(St) = |d(St; b) − d_fs|` of the
final advection distance, where `d_fs` is the **St = 0 limit** — the fluid+settling
distance ([`final_advection_distance_fs`](@ref)), a single common baseline for both
curves (it coincides with the `b = 1` distance in both descriptions). Two curves, both in
the decoupled (`vz`, `St` independent) convention:

* **slow-manifold approximation** ([`final_advection_distance`](@ref)) — cheap, fine grid;
* **full Maxey–Riley** ([`final_advection_distance_mr`](@ref)) — ODE solves, coarse grid
  (`n_mr` points, `St ≥ 0.01`); set `full_mr=false` to skip.

Log–log, with dashed guides `∝ St` and `∝ St²` anchored at the small-St end. Both curves
track `∝ St` (the correction is O(St), carried by the O(St) phase lag), though their
coefficients differ — the reduction gets the order right, not the coefficient.
"""
function final_advection_correction_order_figure(; St_lo=1e-3, St_hi=0.3, n=150,
        eps=0.33, b=0.5, vz=0.05, full_mr=true, n_mr=14, outdir=DEFAULT_FIGDIR)
    d_fs = final_advection_distance_fs(Params(St=1.0, eps=eps, b=b, vz=vz))  # St=0 limit (indep. of St,b)

    # slow-manifold approximation (cheap: fine grid), vs the fluid+settling St=0 baseline
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n)
    aΔ  = [abs(final_advection_distance(Params(St=St, eps=eps, b=b, vz=vz)) - d_fs) for St in Sts]

    plt = plot(Sts, aΔ; xscale=:log10, yscale=:log10, lw=2.5, color=:blue,
               label="slow-manifold approximation", xlabel=L"\mathrm{St}",
               ylabel=L"|d(\mathrm{St};\,b) - d_{\mathrm{fs}}|",
               title="ε=$eps, b=$b, vz=$vz", legend=:bottomright)

    # full Maxey–Riley (expensive ODE solves: coarse grid, St ≥ 0.01), same baseline
    Sts_mr = aΔ_mr = nothing
    if full_mr
        Sts_mr = 10 .^ range(log10(max(St_lo, 1e-2)), log10(St_hi), length=n_mr)
        aΔ_mr  = [abs(final_advection_distance_mr(Params(St=St, eps=eps, b=b, vz=vz)) - d_fs) for St in Sts_mr]
        plot!(plt, Sts_mr, aΔ_mr; seriestype=:scatter, marker=:circle, ms=5, color=:red,
              label="full Maxey–Riley")
    end

    # slope guides anchored at the smallest-St approximation point
    plot!(plt, Sts, aΔ[1] .* (Sts ./ Sts[1]);    ls=:dash, color=:gray,  label=L"\propto \mathrm{St}")
    plot!(plt, Sts, aΔ[1] .* (Sts ./ Sts[1]).^2; ls=:dot,  color=:black, label=L"\propto \mathrm{St}^2")

    mkpath(outdir)
    fn = joinpath(outdir, "final_advection_correction_order_eps$(eps)_b$(b)_vz$(round(vz, digits=4)).svg")
    savefig(plt, fn)
    println("saved ", fn)
    return (; Sts, aΔ, Sts_mr, aΔ_mr)
end

"""
    final_advection_avgstart_vs_st_figure(; St_lo=0.01, St_hi=1.0, n=20,
        eps=0.33, b=0.5, vz=0.05, outdir=DEFAULT_FIGDIR) -> (; Sts, d_avg, d_inst)

Full Maxey–Riley final advection distance vs St, measured from the **phase-averaged
start** ([`period_averaged_start`](@ref) / [`final_advection_distance_mr_avgstart`](@ref))
— i.e. averaging the position over the first oscillation period (delimited by negative→
positive `vₓ` crossings). The dashed curve is the same distance measured from the
instantaneous release point, for comparison. Particle released at fluid velocity.
"""
function final_advection_avgstart_vs_st_figure(; St_lo=0.01, St_hi=1.0, n=20,
        eps=0.33, b=0.5, vz=0.05, outdir=DEFAULT_FIGDIR)
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n)
    d_avg  = Float64[]
    d_inst = Float64[]
    for St in Sts
        p = Params(St=St, eps=eps, b=b, vz=vz)
        s = period_averaged_start(p)
        sol = solve(ODEProblem(maxey_riley!, [0.0, 0.0, eps, 0.0], (0.0, 30/vz), p),
                    abstol=1e-12, reltol=1e-10, save_everystep=false, maxiters=1e9)
        xend = sol.u[end][1]
        push!(d_avg,  xend - s.avgd_x0)
        push!(d_inst, xend)                              # instantaneous start (x_release = 0)
    end

    plot(Sts, d_avg; xscale=:log10, lw=2.5, marker=:circle, ms=4, color=:blue,
         label="from phase-averaged start", xlabel=L"\mathrm{St}",
         ylabel="final advection distance", title="ε=$eps, b=$b, vz=$vz", legend=:best)
    plot!(Sts, d_inst; lw=2, ls=:dash, marker=:diamond, ms=3, color=:red,
          label="from instantaneous release")

    mkpath(outdir)
    fn = joinpath(outdir, "final_advection_avgstart_vs_St_eps$(eps)_b$(b)_vz$(round(vz, digits=4)).svg")
    savefig(fn)
    println("saved ", fn)
    return (; Sts, d_avg, d_inst)
end

"""
    final_advection_avgstart_order_figure(; St_lo=1e-2, St_hi=0.3, n=16,
        eps=0.33, b=0.5, vz=0.05, outdir=DEFAULT_FIGDIR) -> (; Sts, aΔ)

Log–log order-in-St diagnostic for the full-M–R final advection distance measured from
the **phase-averaged start** ([`final_advection_distance_mr_avgstart`](@ref)), against its
St = 0 limit ([`final_advection_distance_fs_avgstart`](@ref)). Guides `∝ St` and `∝ St²`.
Tests whether averaging out the first-period oscillation removes the O(St) boundary term.
"""
function final_advection_avgstart_order_figure(; St_lo=1e-2, St_hi=0.3, n=16,
        eps=0.33, b=0.5, vz=0.05, outdir=DEFAULT_FIGDIR)
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n)
    d0  = final_advection_distance_fs_avgstart(Params(St=0.1, eps=eps, b=b, vz=vz))  # St=0 limit
    aΔ  = [abs(final_advection_distance_mr_avgstart(Params(St=St, eps=eps, b=b, vz=vz)) - d0) for St in Sts]

    plt = plot(Sts, aΔ; xscale=:log10, yscale=:log10, seriestype=:scatter, marker=:circle,
               ms=5, color=:blue, label="M–R, phase-averaged start", xlabel=L"\mathrm{St}",
               ylabel=L"|d_{\mathrm{avg}}(\mathrm{St}) - d_{\mathrm{avg}}(0)|",
               title="ε=$eps, b=$b, vz=$vz", legend=:bottomright)
    plot!(plt, Sts, aΔ[1] .* (Sts ./ Sts[1]);    ls=:dash, color=:gray,  label=L"\propto \mathrm{St}")
    plot!(plt, Sts, aΔ[1] .* (Sts ./ Sts[1]).^2; ls=:dot,  color=:black, label=L"\propto \mathrm{St}^2")

    mkpath(outdir)
    fn = joinpath(outdir, "final_advection_avgstart_order_eps$(eps)_b$(b)_vz$(round(vz, digits=4)).svg")
    savefig(plt, fn)
    println("saved ", fn, "   d0=", round(d0, digits=6))
    return (; Sts, aΔ)
end

"""
    final_advection_ddt_order_figure(; St_lo=1e-2, St_hi=0.3, n=14,
        eps=0.33, b=0.5, vz=0.05, outdir=DEFAULT_FIGDIR) -> (; Sts, aΔ_ddt, aΔ_DDt)

Log–log order-in-St diagnostic of the final advection distance (phase-averaged start,
[`final_advection_distance_mr_avgstart`](@ref)) for **both** the particle-following
[`maxey_riley!`](@ref) and DiBenedetto's fluid-`Du/Dt` [`maxey_riley_DDt!`](@ref), against
the shared fluid+settling St=0 baseline. Tests whether the O(St) correction is sensitive
to the added-mass derivative choice (it is not — both track `∝ St`).
"""
function final_advection_ddt_order_figure(; St_lo=1e-2, St_hi=0.3, n=14,
        eps=0.33, b=0.5, vz=0.05, outdir=DEFAULT_FIGDIR)
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n)
    d0  = final_advection_distance_fs_avgstart(Params(St=0.1, eps=eps, b=b, vz=vz))
    aΔ_ddt = [abs(final_advection_distance_mr_avgstart(Params(St=St,eps=eps,b=b,vz=vz);
                  dynamics=maxey_riley!)    - d0) for St in Sts]
    aΔ_DDt = [abs(final_advection_distance_mr_avgstart(Params(St=St,eps=eps,b=b,vz=vz);
                  dynamics=maxey_riley_DDt!) - d0) for St in Sts]

    plt = plot(Sts, aΔ_ddt; xscale=:log10, yscale=:log10, seriestype=:scatter, marker=:circle,
               ms=5, color=:blue, label="M–R, du/dt (particle)", xlabel=L"\mathrm{St}",
               ylabel=L"|d_{\mathrm{avg}}(\mathrm{St}) - d_{\mathrm{avg}}(0)|",
               title="ε=$eps, b=$b, vz=$vz", legend=:bottomright)
    plot!(plt, Sts, aΔ_DDt; seriestype=:scatter, marker=:diamond, ms=5, color=:red,
          label="M–R, Du/Dt (fluid, DiBenedetto)")
    plot!(plt, Sts, aΔ_ddt[1] .* (Sts ./ Sts[1]);    ls=:dash, color=:gray,  label=L"\propto \mathrm{St}")
    plot!(plt, Sts, aΔ_ddt[1] .* (Sts ./ Sts[1]).^2; ls=:dot,  color=:black, label=L"\propto \mathrm{St}^2")

    mkpath(outdir)
    fn = joinpath(outdir, "final_advection_ddt_order_eps$(eps)_b$(b)_vz$(round(vz, digits=4)).svg")
    savefig(plt, fn)
    println("saved ", fn)
    return (; Sts, aΔ_ddt, aΔ_DDt)
end

"""
    make_figures_comp_final_dist(p::Params; St_lo=0.01, St_hi=1.0, n=15,
                                 include_rest=true, outdir=DEFAULT_FIGDIR)
        -> (; Sts, d_fs, d_mr, d_rest, d_ham, d_froz, d_coup)

Compare the final advection distance across five descriptions, sweeping St (log-spaced,
`p.St` ignored; `eps, b, vz` from `p`), infinite depth:

1. `d_mr`   — full Maxey–Riley released ON the collapsed slow manifold at (0,0)
             (`v = [Re A, Im A - vz]`) → `final_advection_distance_mr`.
2. `d_rest` — full Maxey–Riley released at `(vx,vz) = (0,0)` (from rest) at (0,0).
             Included only when `include_rest=true` (otherwise `NaN`, not plotted).
3. `d_ham`  — Hamiltonian (isobar) asymptotics from (0,0) → `final_advection_distance`.
4. `d_froz` — wave-averaged, drift integrated along the frozen leading path
             `z_* = z0 - vz t` (closed form), started at the M–R first-period average
             `(avgd_x0, avgd_z0)`.
5. `d_coup` — wave-averaged, coupled `(ẋ,ż)` integrated with `ode_path_gen`
             ([`wave_averaged_drift!`](@ref)), started at the same average.

The wave-averaged distances are `x_end` (they keep the `avgd_x0` offset). Two figures:
plot 1 = each minus the common fluid+settling St=0 baseline; plot 2 = the others minus
the on-slow-manifold full Maxey–Riley.
"""
function make_figures_comp_final_dist(p::Params; St_lo=0.01, St_hi=1.0, n=15,
                                      include_rest::Bool=true, outdir=DEFAULT_FIGDIR)
    Sts = 10 .^ range(log10(St_lo), log10(St_hi), length=n)
    bp  = 1 - p.b
    d_fs = final_advection_distance_fs(p)         # common St=0 baseline (fluid+settling, from origin)

    d_mr = similar(Sts); d_ham = similar(Sts); d_froz = similar(Sts); d_coup = similar(Sts)
    d_rest = fill(NaN, length(Sts))               # optional: full M–R released from rest at (0,0)
    for (i, St) in enumerate(Sts)
        q = Params(St=St, eps=p.eps, b=p.b, vz=p.vz)
        A = amplitude(q)
        d_mr[i]  = final_advection_distance_mr(q)                     # full M–R, on-manifold at (0,0)
        if include_rest
            sol_r = solve(ODEProblem(maxey_riley!, [0.0,0.0,0.0,0.0], (0.0, 30/q.vz), q),
                          abstol=1e-11, reltol=1e-10, save_everystep=false, maxiters=1e9)
            d_rest[i] = sol_r.u[end][1]                              # full M–R from rest at (0,0)
        end
        d_ham[i] = final_advection_distance(q)                        # Hamiltonian isobar from (0,0)
        s = period_averaged_start(q; u0=[0.0, 0.0, real(A), imag(A) - q.vz])   # M–R first-period average
        C = 1 - bp*St^2 + 2*bp*St*q.vz - q.vz^2
        d_froz[i] = s.avgd_x0 + q.eps^2*exp(2*s.avgd_z0)/(2*q.vz)*C   # frozen z_*, from average
        sol = ode_path_gen(wave_averaged_drift!, [s.avgd_x0, s.avgd_z0], (0.0, 20/q.vz), q; dtmax=0.1)
        d_coup[i] = sol.u[end][1]                                     # coupled, from average
    end

    ttl = "ε=$(p.eps), b=$(p.b), vz=$(p.vz)"
    restlab = "full Maxey–Riley released at (vx,vz)=(0,0)"
    # Plot 1: difference from the common fluid+settling baseline
    plt1 = plot(Sts, d_mr .- d_fs; xscale=:log10, lw=2, marker=:square, ms=4, color=:red,
                label="full Maxey–Riley released on slow manifold", xlabel=L"\mathrm{St}",
                ylabel=L"d(\mathrm{St}) - d_{\mathrm{fluid+settling}}", title=ttl, legend=:bottomleft)
    include_rest && plot!(plt1, Sts, d_rest .- d_fs; lw=2, marker=:hexagon, ms=4, color=:purple, label=restlab)
    plot!(plt1, Sts, d_ham  .- d_fs; lw=2, marker=:circle,    ms=4, color=:blue,     label="Hamiltonian asymptotics")
    plot!(plt1, Sts, d_froz .- d_fs; lw=2, marker=:utriangle, ms=4, color=:orange,   label="wave-avg, frozen z_*")
    plot!(plt1, Sts, d_coup .- d_fs; lw=2, marker=:diamond,   ms=4, color=:seagreen, label="wave-avg, coupled")
    mkpath(outdir)
    fn1 = joinpath(outdir, "final_dist_comp_vs_fluidsettling_eps$(p.eps)_b$(p.b)_vz$(round(p.vz, digits=4)).svg")
    savefig(plt1, fn1); println("saved ", fn1)

    # Plot 2: the others minus the full Maxey–Riley released on the slow manifold
    plt2 = plot(Sts, d_ham .- d_mr; xscale=:log10, lw=2, marker=:circle, ms=4, color=:blue,
                label="Hamiltonian asymptotics", xlabel=L"\mathrm{St}",
                ylabel=L"d(\mathrm{St}) - d_{\mathrm{M\!-\!R\ (slow\ manifold)}}", title=ttl, legend=:bottomleft)
    include_rest && plot!(plt2, Sts, d_rest .- d_mr; lw=2, marker=:hexagon, ms=4, color=:purple, label=restlab)
    plot!(plt2, Sts, d_froz .- d_mr; lw=2, marker=:utriangle, ms=4, color=:orange,   label="wave-avg, frozen z_*")
    plot!(plt2, Sts, d_coup .- d_mr; lw=2, marker=:diamond,   ms=4, color=:seagreen, label="wave-avg, coupled")
    fn2 = joinpath(outdir, "final_dist_comp_vs_maxeyriley_eps$(p.eps)_b$(p.b)_vz$(round(p.vz, digits=4)).svg")
    savefig(plt2, fn2); println("saved ", fn2)

    return (; Sts, d_fs, d_mr, d_rest, d_ham, d_froz, d_coup)
end

"""
    series_paths_figure(P; cases=PANEL_CASES, radius=:lambert, zsink=4.0, outdir=DEFAULT_FIGDIR)

Paths recovered from the order-`P` series (first order in δ, see `src/series.jl`) against
the full Maxey–Riley equations and the reduced (slaved) ODE, one panel per release
`(p, X0, z0)` in `cases`, each run until the particle reaches `z ≈ -zsink`. Panels with
`e·μ(φ0) ≥ 1` (`μ = e^{H0 + v_s φ}`, the max of |ζ| over a cycle; it only decreases along the
path, so its release value decides convergence) are drawn in red. Prints a table with `eμ(φ0)`
and the max path errors `|Δ(x,z)|` at equal t, relative to the Maxey–Riley drift
`|x_MR(t_end) - X0|`; titles give the relative error of the final x. Writes `figures/series_paths_P\$(P).svg` and returns the table rows.
"""
function series_paths_figure(P::Int; cases=PANEL_CASES, radius=:lambert, zsink=4.0,
                             outdir=PANEL_FIGDIR)
    rows = []; plts = []
    println("e·μ(φ0) = e·e^{H0 + v_s φ0}: μ only decreases along the path (v_s > 0, φ decreasing),\n" *
            "so the series converge on the whole path iff eμ(φ0) < 1.")
    println(rpad("(St, eps, b, vS)  X0  z0", 34), lpad("eμ", 7), lpad("terms", 7),
            lpad("rel err vs red", 15), lpad("rel err vs MR", 15), lpad("red vs MR", 12))
    for (j, (p, X0, z0)) in enumerate(cases)
        tend = (zsink + z0)/p.vz
        red = reduced_reference(p, tend; X0, z0)
        mr = mr_reference(p, tend; X0, z0)
        tref = min(red.t[end], mr.t[end])          # an integration may stop early (blow-up)
        tref < tend && @warn "reference integration stopped at t = $tref < $tend" p X0 z0
        ts = range(0, tref, length=4000)
        drift = abs(mr(tref)[1] - X0)              # errors are relative to the MR drift
        e_rm = maximum(hypot(red(t)[1] - mr(t)[1], red(t)[2] - mr(t)[2]) for t in ts)/drift
        eμ = ℯ*series_mu0(p; X0, z0)
        ok = eμ < 1
        sp = try
            series_path(p, P; X0, z0, tend, radius)
        catch err
            err isa DomainError || rethrow()
            nothing                       # Lambert W argument fell below -1/e
        end
        e_red = sp === nothing || isempty(sp.t) ? NaN : path_error(sp, red)/drift
        e_mr  = sp === nothing || isempty(sp.t) ? NaN : path_error(sp, mr)/drift
        tc = sp === nothing || isempty(sp.t) ? 0.0 : min(tref, sp.t[end])
        rel = tc < 0.95tref ? NaN : rel_xerr(mr(tc)[1], _interp(sp, tc)[1], X0)
        r4(x) = round(x, sigdigits=3)
        println(rpad("($(p.St), $(p.eps), $(p.b), $(p.vz))  $(round(X0, digits=2))  $z0", 34),
                lpad(r4(eμ), 7), lpad(sp === nothing ? "-" : string(length(sp.terms.tser)), 7),
                lpad(r4(e_red), 15), lpad(r4(e_mr), 15), lpad(r4(e_rm), 12),
                ok ? "" : "   <- eμ(φ0) ≥ 1, outside convergence")
        push!(rows, (; p, X0, z0, eμ, ok, e_red, e_mr, e_rm, rel))

        xr = [mr(t)[1] for t in ts]; zr = [mr(t)[2] for t in ts]
        pad(v) = (lo = minimum(v); hi = maximum(v); d = 0.08*(hi - lo); (lo - d, hi + d))
        ttl = _lt(_case_ltx(p, X0) * ",\\ z_0=$z0",
                  "e\\mu(\\phi_0)=$(_lnum(eμ)),\\ \\mathcal{E}=$(_lnum(rel))")
        a = plot(xlabel=L"x", ylabel=L"z", title=ttl, titlefontsize=10,
                 legend=j == 1 ? :bottomleft : false,
                 xlims=pad(xr), ylims=pad(zr); _bad_style(!ok)...)
        plot!(a, xr, zr, color=:black, lw=2.5, label=_lt(_lrm("Maxey–Riley")))
        plot!(a, [red(t)[1] for t in ts], [red(t)[2] for t in ts], color=:gray, lw=1.2,
              ls=:dash, label=_lt(_lrm("collapsed ODE")))
        if sp === nothing
            annotate!(a, mean(pad(xr)), mean(pad(zr)), text(_lt(_lrm("series failed"), "(W_0\\ " * _lrm("argument") * "<-1/e)"), 9, :red))
        else
            plot!(a, sp.x, sp.z, color=:orange, lw=1, label=_lt("\\mathrm{series},\\ P=$P"))
        end
        push!(plts, a)
    end
    nc = 4; nr = cld(length(plts), nc)
    plt = plot(plts..., layout=(nr, nc), size=(1600, 400nr), left_margin=5Plots.mm,
               bottom_margin=4Plots.mm, legendfontsize=8,
               plot_title=_lt(_lrm("series (") * "P=$P" * _lrm(") vs Maxey–Riley and the collapsed ODE") *
                              "\\qquad (" * ERR_DEF * ";\\ " * _lrm("red: ") * "e\\mu(\\phi_0)\\geq1)"),
               plot_titlefontsize=14)
    mkpath(outdir)
    fn = joinpath(outdir, "series_paths_P$(P)$(radius == :series ? "_Rseries" : "").svg")
    savefig(plt, fn); println("saved ", fn)
    return rows
end

"""
    b1_slow_distance_figure(; params=unique(first.(PANEL_CASES)), X0s=(0, π/2, π, 3π/2), z0s=(0.0, -1.0), tend=40.0,
                            outdir=DEFAULT_FIGDIR)

Distance `d(t) = |B₁ - B₁⁽ˢ⁾|` of the full Maxey–Riley solution from the slow value
`B₁⁽ˢ⁾ = -i St N B₃ B₄` (see [`b_coordinates`](@ref)), for releases at every `(X0, z0)` with
five initial velocities (columns): slaved slow manifold (`B₁ = B₁⁽ˢ⁾`), Hamiltonian manifold
(`B₁ = 0`), zero velocity, fluid velocity `ε u`, and fluid velocity plus settling
`ε u - v_s e_z`. One row per parameter set; colour = `X0`, dashed = deeper `z0`. The dotted
grey line is `|B₁⁽ˢ⁾|` along the slaved release from `(X0s[1], z0s[1])`, for scale; the
dash-dotted line is `e^{-t/St}`. A cross marks a release whose integration stopped
(particle thrown out of the water).
`corrected=true` measures against the invariant-manifold value `B₁⁽ˢ⁾/(1 - 2 St v_s)` and
releases the "slaved" column on that manifold. Writes `figures/b1_slow_distance[_corrected].svg`.
"""
function b1_slow_distance_figure(; corrected=false, params=unique(first.(PANEL_CASES)),
                                 X0s=(0.0, π/2, π, 3π/2), z0s=(0.0, -1.0), tend=40.0,
                                 outdir=PANEL_FIGDIR)
    kinds = [("slaved slow manifold", :slaved), ("Hamiltonian manifold (B₁ = 0)", :ham),
             ("zero velocity", :zero), ("fluid velocity εu", :fluid),
             ("fluid velocity − v_s e_z", :fluidsettle)]
    function v0(p, kind, X0, z0)
        A = amplitude(p); w = exp(z0)*A*cis(X0)
        kind == :slaved && (f = slaved_flow(p; corrected)(X0, z0); return (1 + f[1], f[2]))
        kind == :ham && return (real(w), -p.vz + imag(w))
        kind == :zero && return (0.0, 0.0)
        u = p.eps*exp(z0) .* (cos(X0), sin(X0))
        kind == :fluid && return u
        return (u[1], u[2] - p.vz)
    end
    cols = [:royalblue, :darkorange, :seagreen, :crimson]
    ts = range(0, tend, length=2000)
    plts = []
    for (ip, p) in enumerate(params), (ik, (name, kind)) in enumerate(kinds)
        a = plot(yscale=:log10, xlabel=L"t", ylabel=ik == 1 ? L"|B_1 - B_1^{(s)}|" : "",
                 title=(ik == 1 ? "St=$(p.St) ε=$(p.eps) b=$(p.b) v_s=$(p.vz)\n" : "\n") * name,
                 titlefontsize=8, ylims=(1e-8, 1e1), legend=(ip == 1 && ik == 3) ? :topright : false,
                 legendfontsize=6)
        for (iX, X0) in enumerate(X0s), (iz, z0) in enumerate(z0s)
            vx, vz = v0(p, kind, X0, z0)
            sol = solve(ODEProblem(maxey_riley!, [X0, z0, vx, vz], (0.0, tend), p), Vern9();
                        abstol=1e-12, reltol=1e-12)
            tt = filter(t -> t <= sol.t[end], ts)     # integration stops if the particle blows up
            d = [max(b_coordinates(p, sol(t)..., t; corrected).d, 1e-16) for t in tt]
            c = cols[mod1(iX, length(cols))]
            plot!(a, tt, d, color=c, ls=iz == 1 ? :solid : :dash, lw=1.2,
                  label="X₀=$(round(X0, digits=2)), z₀=$z0")
            if !SciMLBase.successful_retcode(sol)
                scatter!(a, [tt[end]], [min(d[end], 5.0)], color=c, marker=:x, ms=6, msw=2, label="")
                println("blow-up: St=$(p.St) b=$(p.b) $name  X0=$(round(X0, digits=2)) z0=$z0 at t=$(round(sol.t[end], digits=2))")
            end
        end
        vx, vz = v0(p, :slaved, X0s[1], z0s[1])
        sol = solve(ODEProblem(maxey_riley!, [X0s[1], z0s[1], vx, vz], (0.0, tend), p), Vern9();
                    abstol=1e-12, reltol=1e-12)
        plot!(a, ts, [abs(b_coordinates(p, sol(t)..., t).B1s) for t in ts], color=:gray, ls=:dot,
              lw=1.5, label="|B₁⁽ˢ⁾| (scale)")
        plot!(a, ts, exp.(-ts ./ p.St), color=:black, ls=:dashdot, lw=0.8, label="exp(−t/St)")
        push!(plts, a)
    end
    plt = plot(plts..., layout=(length(params), length(kinds)), size=(1750, 380*length(params)),
               left_margin=6Plots.mm, bottom_margin=5Plots.mm, top_margin=3Plots.mm)
    mkpath(outdir)
    fn = joinpath(outdir, "b1_slow_distance$(corrected ? "_corrected" : "").svg")
    savefig(plt, fn); println("saved ", fn)
    return plt
end

"""
    slow_manifold_comparison_figure(; cases=PANEL_CASES, release=:zero, tstart=st -> 10st,
                                    zsink=4.0, outdir=DEFAULT_FIGDIR)

Old (adiabatic, `B₁ = -i St N B₃B₄`) vs new (invariant, `B₁ = -i St N B₃B₄/(1 - 2St v_s)`)
reduced ODE against full Maxey–Riley. Maxey–Riley is released at `(X0, z0)` with velocity
`release` (`:zero`, `:fluid`, `:old` or `:new` = on that slow manifold). Both reduced ODEs
are started from Maxey–Riley's position at `t* = tstart(St)` (after the fast transient;
`tstart = _ -> 0.0` starts them at the release) and run until `z ≈ -zsink`. Per case: the
`(x, z)` paths and the error `|Δ(x, z)|` at equal `t`, relative to the Maxey–Riley drift
`|x_MR(t_end) - X0|`; titles and the table give relative errors of the final x. Writes
`figures/slow_manifold_comparison_<release>.svg` and returns the table rows.
"""
function slow_manifold_comparison_figure(; cases=PANEL_CASES, release=:zero,
                                         tstart=st -> 10st, zsink=4.0, outdir=PANEL_FIGDIR)
    rows = []; plts = []
    println(rpad("(St, eps, b, vS)", 24), lpad("2St·vS", 8), lpad("t*", 6), lpad("max err old", 13),
            lpad("max err new", 13), lpad("rel x_end old", 14), lpad("rel x_end new", 14))
    for (j, (p, X0, z0)) in enumerate(cases)
        tend = (zsink + z0)/p.vz
        v = release == :zero  ? (0.0, 0.0) :
            release == :fluid ? p.eps*exp(z0) .* (cos(X0), sin(X0)) :
            release in (:old, :new) ? (f = slaved_flow(p; corrected=release == :new)(X0, z0);
                                      (1 + f[1], f[2])) :
            throw(ArgumentError("release must be :zero, :fluid, :old or :new"))
        mr = solve(ODEProblem(maxey_riley!, [X0, z0, v[1], v[2]], (0.0, tend), p), Vern9();
                   abstol=1e-11, reltol=1e-11, maxiters=10^8)
        ts0 = tstart(p.St); u = mr(ts0)
        old = reduced_reference(p, tend; X0=u[1] - ts0, z0=u[2], t0=ts0)
        new = reduced_reference(p, tend; X0=u[1] - ts0, z0=u[2], t0=ts0, corrected=true)
        te = min(mr.t[end], old.t[end], new.t[end])
        ts = range(ts0, te, length=4000)
        drift = abs(mr(te)[1] - X0)
        err(sol) = [hypot(sol(t)[1] - mr(t)[1], sol(t)[2] - mr(t)[2])/drift for t in ts]
        eo = err(old); en = err(new)
        dxo = rel_xerr(mr(te)[1], old(te)[1], X0); dxn = rel_xerr(mr(te)[1], new(te)[1], X0)
        r3(x) = round(x, sigdigits=3)
        println(rpad("($(p.St), $(p.eps), $(p.b), $(p.vz))", 24), lpad(r3(2p.St*p.vz), 8),
                lpad(r3(ts0), 6), lpad(r3(maximum(eo)), 13), lpad(r3(maximum(en)), 13),
                lpad(r3(dxo), 14), lpad(r3(dxn), 14))
        push!(rows, (; p, X0, z0, eo=maximum(eo), en=maximum(en), dxo, dxn))

        X0l = X0 == 0 ? "" : "  X₀=$(round(X0, sigdigits=2))"
        ttl = "St=$(p.St) ε=$(p.eps) b=$(p.b) v_s=$(p.vz)$X0l  (2St·v_s=$(r3(2p.St*p.vz)))\n" *
              "rel. err x_end: old $(r3(dxo)), new $(r3(dxn))"
        tf = range(0, te, length=6000)
        a = plot(xlabel=L"x", ylabel=L"z", title=ttl, titlefontsize=8,
                 legend=j == 1 ? :bottomleft : false, legendfontsize=6)
        plot!(a, [mr(t)[1] for t in tf], [mr(t)[2] for t in tf], color=:black, lw=2.5, label="Maxey–Riley")
        plot!(a, [old(t)[1] for t in ts], [old(t)[2] for t in ts], color=:royalblue, lw=1.2,
              ls=:dash, label="old (adiabatic)")
        plot!(a, [new(t)[1] for t in ts], [new(t)[2] for t in ts], color=:crimson, lw=1.0,
              label="new (invariant)")
        scatter!(a, [u[1]], [u[2]], color=:black, ms=3, label="start of reduced, t*")
        b = plot(xlabel=L"t", ylabel=L"|\Delta(x,z)|/|x_{\rm end}-X_0|", yscale=:log10, title="relative error vs Maxey–Riley",
                 titlefontsize=8, legend=j == 1 ? :bottomright : false, legendfontsize=6)
        plot!(b, ts, max.(eo, 1e-12), color=:royalblue, lw=1.2, label="old")
        plot!(b, ts, max.(en, 1e-12), color=:crimson, lw=1.2, label="new")
        push!(plts, a, b)
    end
    nr = cld(length(plts), 4)
    plt = plot(plts..., layout=(nr, 4), size=(1600, 340nr), left_margin=6Plots.mm,
               bottom_margin=5Plots.mm)
    mkpath(outdir)
    fn = joinpath(outdir, "slow_manifold_comparison_$(release).svg")
    savefig(plt, fn); println("saved ", fn)
    return rows
end

# Canonical parameter sets that reproduce the paper figures. This is the single record of
# "which p makes which figure" (it used to live one-per-file in scripts/).
"""
    make_all_figures(; outdir=DEFAULT_FIGDIR, include_st_sweep=true)

Regenerate every figure with its canonical parameter set — one call rebuilds `figures/`.
`include_st_sweep=false` skips the slow `st_accuracy_figure` sweep.

From the shell: `julia --project=. -e 'using MSA; make_all_figures()'`.
"""
function make_all_figures(; outdir=DEFAULT_FIGDIR, include_st_sweep=true)
    mr_fs_isobar_figure(Params(St=0.5, eps=0.33, b=0.5, vz=0.05); outdir)
    compare_full_fs_ham(Params(St=0.5, eps=0.33, b=0.9, vz=0.05); outdir)
    # coupled-physics set (θ = 1-b, so vz = St(1-b)) for the Hamiltonian / σ-ω figures
    pc = Params(St=0.8, eps=0.33, b=0.9, vz=0.8*(1 - 0.9))
    b3_contours(pc; outdir)
    xz_contours(pc; outdir)
    sigma_omega_contours(pc; outdir)
    sigma_omega_recovery_figure(pc; outdir)
    final_advection_vs_st_figure(; outdir)
    final_advection_correction_order_figure(; outdir, full_mr=include_st_sweep)
    include_st_sweep && st_accuracy_figure(; outdir)
    return nothing
end
