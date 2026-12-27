# Slow-manifold amplitude, Hamiltonian, and linear (eigen) data — all pure functions
# of `p::Params`, in the v_z convention. The old `θ` (terminal velocity `St*θ`) maps to
# `θ = vz/St` here, so every `St*θ` becomes `vz` and every `St²*θ` becomes `St*vz`.

"""
    eigendata(p::Params) -> (; lambda1, lambda3, vhat, M)

Linear data of the reduced `(σ, ω)` system about its fixed point:
* `lambda1 = -1/St`                                   — fast eigenvalue
* `lambda3 = -vz - im`                                — slow eigenvalue (`= -St*θ - i`)
* `M       = (1 - i St - St*vz)/(ε (1-b))`            — appears in `A` and the Hamiltonian
* `vhat    = conj(M) = (St²θ - i St - 1)/(ε (b-1))`   — spans the slow eigenspace

Singular at `b = 1` (the tracer limit), where the slow eigenspace degenerates but the
response amplitude [`amplitude`](@ref) stays finite (`A = ε`).
"""
function eigendata(p::Params)
    St = p.St; eps = p.eps; b = p.b; vz = p.vz
    lambda1 = -1/St
    lambda3 = -vz - im
    M    = (1 - im*St - St*vz) / (eps*(1 - b))
    vhat = conj(M)
    return (; lambda1, lambda3, vhat, M)
end

"""
    amplitude(p::Params) -> ComplexF64

Complex response amplitude `A` of the particle on the slow manifold:
`A = b ε + (1-b) ε / (1 - i St - vz St)`  (so `A = ε` exactly when `b = 1`).
"""
function amplitude(p::Params)
    St = p.St; eps = p.eps; b = p.b; vz = p.vz
    return b*eps + (1 - b)*eps / (1 - im*St - vz*St)
end

"""
    hamiltonian(p::Params) -> Function

Generating Hamiltonian (stream function) of the slow-manifold flow in wave-frame
coordinates `(X, z)`, `X = x - t`:
`H(X, z) = -z + vz X + eᶻ Re(A e^{iX})`,  `A = amplitude(p)`.
Its level curves are the isobars. Returns the closure `H(X, z)`.
"""
function hamiltonian(p::Params)
    A = amplitude(p); vz = p.vz
    return (X, z) -> -z + vz*X + exp(z)*real(A*exp(im*X))
end

"""
    xdot(p::Params) -> Function

Wave-frame velocity `dX/dt = -1 + eᶻ Re(A e^{iX})` on the slow manifold.
Returns the closure `Xdot(X, z)`.
"""
function xdot(p::Params)
    A = amplitude(p)
    return (X, z) -> -1 + exp(z)*real(A*exp(im*X))
end

"""
    hamiltonian_B3(p::Params) -> Function

The reduced Hamiltonian in the slow-eigenspace coordinate `B₃` (before unwrapping to
`(X, z)`):
`H̄(B₃) = -i λ₃ log(B̄₃) + (1 + b ε M̄) B̄₃ + i λ̄₃ log(B₃) + (1 + b ε M) B₃`.
Multivalued through `log`; becomes single-valued once written in `(X, z)`
(see [`hamiltonian`](@ref)). Returns the closure `Hbar(B3)`.
"""
function hamiltonian_B3(p::Params)
    ed = eigendata(p); b = p.b; eps = p.eps
    l3 = ed.lambda3; M = ed.M
    return B3 -> -im*l3*log(conj(B3)) + (1 + b*eps*conj(M))*conj(B3) +
                  im*conj(l3)*log(B3) + (1 + b*eps*M)*B3
end

"""
    projection(p::Params) -> Matrix{ComplexF64}

Orthogonal projector (4×4) onto the slow eigenspace `span(v₃, v₄)` of the reduced
`(σ, ω)` system, used to collapse a full `(σ, ω)` state onto the slow manifold.
"""
function projection(p::Params)
    vh = eigendata(p).vhat
    A = ComplexF64[0 vh; conj(vh) 0; 1 0; 0 1]
    return A * (transpose(A)*A)^(-1) * transpose(A)
end

"""
    ham_trafo(p::Params) -> Function

Evaluate the reduced Hamiltonian at a full `(σ, ω)` state: collapse `(σ, ω)` onto the
slow eigenspace (subtract the fixed point, project, add it back), decompose into `B₃`,
and return `H̄(B₃)`. Returns the closure `(sigma, omega) -> H`.
"""
function ham_trafo(p::Params)
    vh = eigendata(p).vhat; vz = p.vz
    P = projection(p)
    Hbar = hamiltonian_B3(p)
    fp = ComplexF64[0, 0, -1 - im*vz, -1 + im*vz]
    A = ComplexF64[0 vh; conj(vh) 0; 1 0; 0 1]
    Apinv = pinv(A)
    return function (sigma, omega)
        collapsed = P*(ComplexF64[sigma, conj(sigma), omega, conj(omega)] - fp) + fp
        s_s = collapsed[1]; o_s = collapsed[3]
        B = Apinv * (ComplexF64[s_s, conj(s_s), o_s, conj(o_s)] - fp)
        return Hbar(B[1])
    end
end

"""
    b_coordinates(p::Params, x, z, vx, vz, t; corrected=false) -> (; B1, B3, B1s, d)

Eigen-coordinates of a lab-frame state (paper2.tex, "Transform to (B_j)"):
`σ = e^{z-i(x-t)}`, `ω = ẋ - 1 + i ż - b ε e^{z+i(x-t)}`, `Ξ = Σ B_j v_j` with
`v₃ = (0, M, 1, 0)`, `v₄ = (M̄, 0, 0, 1)`, so `B₃ = σ̄/M`, `B₄ = B̄₃` and
`B₁ = ω + 1 + i v_s - B₃`. Also returns the slow value `B₁⁽ˢ⁾ = -i St N B₃ B₄`
(`N = 1 + b ε M̄`) and `d = |B₁ - B₁⁽ˢ⁾|`. `corrected=true` divides `B₁⁽ˢ⁾` by
`1 - 2 St v_s` (quadratic invariant manifold, see [`slaved_amplitude`](@ref)).
"""
function b_coordinates(p::Params, x, z, vx, vz, t; corrected=false)
    M = eigendata(p).M
    N = 1 + p.b*p.eps*conj(M)
    σ = exp(z - im*(x - t))
    ω = vx - 1 + im*vz - p.b*p.eps*exp(z + im*(x - t))
    B3 = conj(σ)/M
    B1 = ω + 1 + im*p.vz - B3
    B1s = -im*p.St*N*abs2(B3)/(corrected ? 1 - 2p.St*p.vz : 1.0)
    return (; B1, B3, B1s, d=abs(B1 - B1s))
end
