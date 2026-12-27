# First-order (in δ) path recovery from the series representation of paper2.tex,
# section "Series representations".
#
# Every quantity is a truncated exponential sum
#
#     C_P(φ) = Σ_{p=0}^{P} Σ_{|k|≤p} c_{pk} e^{(p v_s + i k) φ},   stored as Dict (p,k) => c_{pk}.
#
# Building blocks (m = e^{H0 + v_s φ}, ζ = -m cos φ, T = R0 cos φ = -ζ e^T):
#
#     R0      = m Σ_{n≥0} (n+1)^{n-1}/n! (-ζ)^n
#     T       =   Σ_{n≥1} n^{n-1}/n!     (-ζ)^n
#     1/(1-T) =   Σ_{n≥0} (-1)^n n^n/n!   ζ^n
#
# and everything else by products (truncated at p ≤ P):
#
#     H1    = α ∫_{φ0}^{φ} R0² dφ' - β/2 [R0²(φ) - R0²(φ0)]
#     dt/dφ = -1/(1-T) + δ[ β R0²/(1-T)² - H1 T/(1-T)³ ]
#     R1    = H1 R0/(1-T)
#
# with δ = -1, α = -St κ_r/|κ|², β = -St κ_i/|κ|², κ = (1 - i b St - b St v_s)/(1-b).
# Lab frame: R = |A| e^z, φ = x - t + arg A.

const ExpSum = Dict{Tuple{Int,Int},ComplexF64}

es_const(c) = ExpSum((0, 0) => complex(float(c)))

"a + s*b (new ExpSum)."
function es_add(a::ExpSum, b::ExpSum, s=1.0)
    out = copy(a)
    for (key, v) in b
        out[key] = get(out, key, 0.0im) + s*v
    end
    out
end
es_scale(a::ExpSum, s) = ExpSum(key => s*v for (key, v) in a)

"a*b, dropping terms with p > P."
function es_mul(a::ExpSum, b::ExpSum, P::Int)
    out = ExpSum()
    for ((pa, ka), va) in a, ((pb, kb), vb) in b
        p = pa + pb
        p > P && continue
        key = (p, ka + kb)
        out[key] = get(out, key, 0.0im) + va*vb
    end
    out
end

"Σ_n coef[n+1] x^n, given the powers xp[n+1] = x^n."
function es_powerseries(coef, xp)
    out = ExpSum()
    for n in 0:min(length(coef), length(xp)) - 1
        for (key, v) in xp[n+1]
            out[key] = get(out, key, 0.0im) + coef[n+1]*v
        end
    end
    out
end

"""
    es_int(a, vs, φ0) -> (F, lin)

Antiderivative vanishing at `φ0`: `∫_{φ0}^{φ} a = lin*(φ - φ0) + F(φ)`, where `lin = c₀₀`
is the secular part and `F` stays in the class (integration constant in the (0,0) slot).
"""
function es_int(a::ExpSum, vs, φ0)
    out = ExpSum(); lin = 0.0im
    for ((p, k), v) in a
        if p == 0 && k == 0
            lin += v
            continue
        end
        λ = p*vs + im*k
        w = v/λ
        out[(p, k)] = get(out, (p, k), 0.0im) + w
        out[(0, 0)] = get(out, (0, 0), 0.0im) - w*exp(λ*φ0)
    end
    (out, real(lin))
end

"Evaluate (real part) at a vector of φ."
function es_eval(a::ExpSum, vs, φs::AbstractVector)
    keys_ = collect(keys(a)); vals = [a[k] for k in keys_]
    P = maximum(first, keys_; init=0)
    out = zeros(length(φs))
    Ep = zeros(P + 1); Zp = zeros(ComplexF64, 2P + 1)
    for (i, φ) in enumerate(φs)
        e = exp(vs*φ); z = cis(φ)
        Ep[1] = 1.0; for q in 1:P; Ep[q+1] = Ep[q]*e; end
        Zp[P+1] = 1.0; for q in 1:P; Zp[P+1+q] = Zp[P+q]*z; Zp[P+1-q] = conj(Zp[P+1+q]); end
        s = 0.0im
        for (j, (p, k)) in enumerate(keys_)
            s += vals[j]*Ep[p+1]*Zp[P+1+k]
        end
        out[i] = real(s)
    end
    out
end
es_eval(a::ExpSum, vs, φ::Real) = es_eval(a, vs, [φ])[1]

"""Series constants of the reduced model: (; A, absA, argA, α, β, δ, vs).
`corrected=true` divides α, β by `1 - 2 St v_s` (invariant instead of adiabatic manifold)."""
function series_constants(p::Params; corrected=false)
    A = amplitude(p)
    σk = p.St*(1 - p.b)/(1 - im*p.b*p.St - p.b*p.St*p.vz)   # St/κ (finite at b = 1)
    corrected && (σk /= 1 - 2p.St*p.vz)
    α = -real(σk); β = imag(σk)                             # -St κ_r/|κ|², -St κ_i/|κ|²
    (; A, absA=abs(A), argA=angle(A), α, β, δ=-1.0, vs=p.vz)
end

"""
    series_terms(p::Params, P; X0=0.0, z0=0.0, corrected=false) -> NamedTuple

All series of the first-order recovery, truncated at order `P`, for a release at
wave-frame position `(X0, z0)`. Fields: `R0, T, S` (= 1/(1-T)), `R0sq, H1, R1, dtdφ,
tser, tlin` (t(φ) = tlin*(φ-φ0) + tser(φ)), plus `H0, φ0, Rinit, μ` with
`μ = e^{H0 + v_s φ0}` (the series need `e μ < 1`).
"""
function series_terms(p::Params, P::Int; X0=0.0, z0=0.0, corrected=false)
    c = series_constants(p; corrected); vs = c.vs
    Rinit = c.absA*exp(z0); φ0 = X0 + c.argA
    H0 = log(Rinit) - vs*φ0 - Rinit*cos(φ0)
    eH = exp(H0)

    m = ExpSum((1, 0) => complex(eH))
    ζ = ExpSum((1, 1) => -eH/2 + 0im, (1, -1) => -eH/2 + 0im)
    mζ = es_scale(ζ, -1.0)                                      # -ζ
    pw(x) = (xs = [es_const(1.0)]; for _ in 1:P; push!(xs, es_mul(xs[end], x, P)); end; xs)
    ζp = pw(ζ); mζp = pw(mζ)
    coef(f) = [Float64(f(big(n))) for n in 0:P]

    R0 = es_mul(m, es_powerseries(coef(n -> (n + 1)^(n - 1)/factorial(n)), mζp), P)
    T  = es_powerseries(coef(n -> n == 0 ? big(0) : n^(n - 1)/factorial(n)), mζp)
    S  = es_powerseries(coef(n -> (-1)^n*BigFloat(n)^n/factorial(n)), ζp)  # 0^0 = 1

    R0sq = es_mul(R0, R0, P)
    S2 = es_mul(S, S, P); S3 = es_mul(S2, S, P)
    IR, lR = es_int(R0sq, vs, φ0)
    @assert lR == 0 "R0² has a (0,0) term"
    H1 = es_add(es_scale(IR, c.α),
                es_add(R0sq, es_const(es_eval(R0sq, vs, φ0)), -1.0), -c.β/2)
    R1 = es_mul(es_mul(H1, R0, P), S, P)
    dtdφ = es_add(es_scale(S, -1.0),
                  es_add(es_scale(es_mul(R0sq, S2, P), c.β),
                         es_mul(H1, es_mul(T, S3, P), P), -1.0), c.δ)
    tser, tlin = es_int(dtdφ, vs, φ0)
    (; c, P, R0, T, S, R0sq, H1, R1, dtdφ, tser, tlin, H0, φ0, Rinit, μ=eH*exp(vs*φ0))
end

"""
    series_path(p::Params, P; X0=0.0, z0=0.0, tend=(4+z0)/p.vz, n=6000, radius=:lambert)
        -> (; t, x, z, φ, terms)

Lab-frame path from the order-`P` series. `t(φ)` is always the series. `R(φ)` is
`radius=:lambert` (Lambert W₀ at H = H0 + δH1, H1 from the series) or `radius=:series`
(R0 + δR1, both from the series). Only samples with `0 ≤ t ≤ tend` are kept.
"""
function series_path(p::Params, P::Int; X0=0.0, z0=0.0, tend=(4 + z0)/p.vz, n=6000,
                     radius=:lambert, corrected=false)
    s = series_terms(p, P; X0, z0, corrected); c = s.c; vs = c.vs
    φs = collect(range(s.φ0, s.φ0 - 1.2*tend, length=n))
    t = s.tlin .* (φs .- s.φ0) .+ es_eval(s.tser, vs, φs)
    if radius == :lambert
        H = s.H0 .+ c.δ .* es_eval(s.H1, vs, φs)
        lR = [Hi + vs*φ - lambertw0(-cos(φ)*exp(Hi + vs*φ)) for (Hi, φ) in zip(H, φs)]
    elseif radius == :series
        lR = log.(es_eval(s.R0, vs, φs) .+ c.δ .* es_eval(s.R1, vs, φs))
    else
        throw(ArgumentError("radius must be :lambert or :series"))
    end
    x = φs .- c.argA .+ t; z = lR .- log(c.absA)
    keep = (t .>= 0) .& (t .<= tend)
    (; t=t[keep], x=x[keep], z=z[keep], φ=φs[keep], terms=s)
end

"Principal-branch Lambert W for real x ≥ -1/e (Halley iteration)."
function lambertw0(x::Float64)
    x < -exp(-1) - 1e-14 && throw(DomainError(x, "below the branch point -1/e"))
    x <= -exp(-1) + 1e-15 && return -1.0
    w = x < 1 ? (q = sqrt(max(2*(ℯ*x + 1), 0.0)); -1 + q - q^2/3 + 11q^3/72) :
                log(x) - log(log(x) + 1)
    abs(x) < 1e-3 && (w = x - x^2)
    for _ in 1:50
        ew = exp(w); f = w*ew - x
        dw = f/(ew*(w + 1) - (w + 2)*f/(2w + 2))
        w -= dw
        abs(dw) < 1e-15*(1 + abs(w)) && break
    end
    w
end

# ------------------------------------------------------------------ reference solutions
"""Slaved (reduced) model in the lab frame, dense Vern9 solution with u = [x, z], started at
time `t0` from wave-frame position `(X0, z0)` (so `x(t0) = X0 + t0`)."""
function reduced_reference(p::Params, tend; X0=0.0, z0=0.0, t0=0.0, tol=1e-12, corrected=false)
    f = slaved_flow(p; corrected)
    rhs!(du, u, _, t) = (v = f(u[1] - t, u[2]); du[1] = 1 + v[1]; du[2] = v[2])
    solve(ODEProblem(rhs!, [X0 + t0, z0], (t0, tend)), Vern9(); abstol=tol, reltol=tol,
          maxiters=10^8)
end

"Full Maxey–Riley released on the slaved slow manifold at (X0, z0); u = [x, z, vx, vz]."
function mr_reference(p::Params, tend; X0=0.0, z0=0.0, tol=1e-11, corrected=false)
    v = slaved_flow(p; corrected)(X0, z0)
    solve(ODEProblem(maxey_riley!, [X0, z0, 1 + v[1], v[2]], (0.0, tend), p), Vern9();
          abstol=tol, reltol=tol, maxiters=10^8)
end

"max over the samples (with t inside the reference's integration range) of |(x,z) - ref(t)|."
path_error(path, ref) = maximum((hypot(path.x[i] - ref(path.t[i])[1], path.z[i] - ref(path.t[i])[2])
                                 for i in eachindex(path.t) if path.t[i] <= ref.t[end]); init=0.0)

"""
    series_mu0(p::Params; X0=0.0, z0=0.0) -> μ(φ0)

`μ = e^{H0 + v_s φ}` at the release, `= R0 e^{-R0 cos φ0}`. μ is the maximum of |ζ| over a wave
cycle and decreases monotonically along the path, so all series converge iff `e·μ(φ0) < 1`.
"""
function series_mu0(p::Params; X0=0.0, z0=0.0)
    c = series_constants(p); R0 = c.absA*exp(z0); φ0 = X0 + c.argA
    R0*exp(-R0*cos(φ0))
end
