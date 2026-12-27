"""
    MSA

Multiple-scales / slow-manifold analysis of a settling, added-mass particle in a
deep-water surface wave (the decoupled Maxey–Riley problem).

All quantities are in the **`v_z` convention**: `Params.vz` is the terminal settling
velocity directly (not `St*θ`); the Maxey–Riley gravity term is `-vz/St`.

Every function takes a `Params` explicitly — there are no module-level globals, and
nothing in `src/` has side effects merely from `using MSA` (figure-makers in
`figures.jl` produce output only when CALLED).

`using MSA` alone re-exports the solver/plotting verbs you need (`solve`, `ODEProblem`,
`plot`, `contour`, `savefig`, `find_zero`, `quadgk`, the `L"..."` macro, ...) — no need
to separately `using DifferentialEquations, Plots`.
"""
module MSA

using Reexport
@reexport using DifferentialEquations
@reexport using Roots
@reexport using QuadGK
@reexport using Plots
@reexport using LaTeXStrings
using LinearAlgebra
using Statistics

include("params.jl")
include("dynamics.jl")
include("hamiltonian.jl")
include("recover.jl")
include("paths.jl")
include("series.jl")
include("comparisons.jl")
include("figures.jl")

# --- public API ---
export Params, update
# dynamics (det-functions for ODEProblem)
export maxey_riley!, maxey_riley_DDt!, fluid_settling!, sigma_omega!, slow_manifold_xz!,
       wave_averaged_drift!
# Hamiltonian / slow manifold
export amplitude, hamiltonian, xdot, eigendata, b_coordinates,
       hamiltonian_B3, projection, ham_trafo
# lab-frame reconstruction from an isobar
export recover_xzt, final_advection_distance, final_advection_distance_mr,
       final_advection_distance_fs, period_averaged_start,
       final_advection_distance_mr_avgstart, final_advection_distance_fs_avgstart
# solver utilities
export ode_path_gen, path_distance_var,
       sigma_omega_ic, sigma_omega_solution, collapse_sigma_omega,
       recover_xz_from_sigma_omega
# figure-makers
export mr_fs_isobar_figure, compare_full_fs_ham, b3_contours, xz_contours,
       sigma_omega_contours, sigma_omega_recovery_figure, st_accuracy_figure,
       final_advection_vs_st_figure, final_advection_correction_order_figure,
       final_advection_avgstart_vs_st_figure, final_advection_avgstart_order_figure,
       final_advection_ddt_order_figure, make_figures_comp_final_dist,
       make_all_figures, figure_suffix
export slaved_amplitude, xdot_slaved, hdot_drift, invert_isobar, slaved_isobar_xz,
       slaved_flow, integrate_slaved
export plot_slaved_isobar
# series representation (first order in δ, truncated at order P)
export series_terms, series_path, series_mu0, series_paths_figure
export b1_slow_distance_figure, slow_manifold_comparison_figure
export method_path, series_lambda, comparison_paths_figure, COMPARISON_CASES, COMPARISON_STRESS_CASES, PANEL_CASES, rel_xerr, b_magnitude_figure, COMPARISON_LEVELS,
       phase_average_sweep, write_sweep_csv, phase_average_heatmaps, make_comparison_figures

end # module
