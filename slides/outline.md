# Slide Outline

## 1. Title and Motivation
- Project title, name, and course context
- Main question: how does a pure PINN compare with a classical FDM on the 1D wave equation?

## 2. Why the Wave Equation
- Canonical PDE with clear physical meaning
- Exact solutions available for simple initial conditions
- Good benchmark for comparing classical solvers and PINNs

## 3. Problem Setup
- PDE, spatial-temporal domain, and boundary conditions
- Case 1: single-mode initial condition
- Case 2: multi-mode initial condition

## 4. FDM Baseline
- Second-order centered finite difference update
- CFL stability condition
- Why FDM is a natural classical reference here

## 5. PINN Method
- Network input/output
- Loss terms: PDE residual, BC, IC displacement, IC velocity
- Pure PINN setup with data loss turned off

## 6. Case 1 Results
- Exact, FDM, and PINN comparison slices
- Key metrics from `case1_single_mode`
- Short interpretation

## 7. Case 2 Results
- Exact, FDM, and PINN comparison slices
- Key metrics from `case2_multi_mode`
- Explain why this case is more challenging for the PINN

## 8. Optional Tuned Case 2 Result
- Introduce `case2_multi_mode_tuned`
- Showing tuned metrics/figure and compare against baseline case 2

## 9. Key Discussion
- FDM is stronger for this forward problem
- PINN remains flexible and physics-constrained
- Sensitivity of PINN performance to problem complexity and configuration

## 10. Conclusion and Future Work
- Main takeaways
- Possible next steps: tuning, inverse problems, richer PDE settings
