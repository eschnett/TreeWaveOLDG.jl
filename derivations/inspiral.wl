(* The inspiral rate of a circular binary to all orders in v: the flux of
   two charges turning on a circle, summed over harmonics, and the
   circular orbits of the orbital energy's Lagrangian, from which
   ḋ = -F/(dE/dd); and the orbit's radial frequency, at which its
   eccentricity oscillates. INSPIRAL.md, "Diagnostics"; INSPIRAL-PLAN.md,
   M7; CODE.md, "Diagnostics".

   Run alone with `wolframscript -file derivations/inspiral.wl`.

   Two particles of equal physical mass M and charges Q₁, Q₂ at opposite
   ends of a diameter d, each at speed v, the orbit turning at Ω = 2v/d.
   K = G M² + κ is the binding constant and κ = Q₁Q₂/4π, as in
   `binding_constant`. x = v², s = √(1 - x) = 1/γ.

   Defines:
     fluxCoefficient[m, k]   c_{mk}, with I_m = Σ_k c_{mk} v^{2m+2k}
     circularSeparation      d(x) on the circular orbits
     circularEnergy          E(x), the orbital energy there
     circularEnergySlope     dE/dd along them
     radialRatio2            (Ω_r/Ω)², the radial frequency's square
   as expressions in M, K, kappa, x and s. *)

If[!ValueQ[$derivationsDirectory],
    $derivationsDirectory = DirectoryName[$InputFileName]];
Get[FileNameJoin[{$derivationsDirectory, "common.wl"}]];

Print["inspiral.wl"];

$Assumptions = 0 < v < 1 && 0 < x < 1 && 0 < s < 1 && M > 0 && K > 0;

(* The flux.

   A charge Q on a circle of radius v/Ω has the field
   Φ = Q/(4πγR(1 - n̂⋅v)) at the retarded time t′ far away, the Liénard-
   Wiechert field of a scalar charge whose density is Q/γ δ³. With
   t = t′ - n̂⋅z(t′) the Fourier coefficient at the harmonic m,
   (1/T) ∫ Φ e^{imΩt} dt, takes dt = (1 - n̂⋅v) dt′, which cancels the
   field's denominator, and is Q/(4πγR) J_m(mv sin θ) times a phase: the
   integral representation of J_m. The second charge, half an orbit
   behind, adds the phase e^{imπ}. The flux is R² ∮ ⟨(∂ₜΦ)²⟩ dΩ, so

       F = Ω²/(4πγ²) Σ_{m≥1} m² (Q₁ + (-1)^m Q₂)² I_m(v),
       I_m(v) = ∫₀^π J_m(mv sin θ)² sin θ dθ.

   That is exact for a rigidly turning pair; only a sum over m remains. *)

Ij[m_, v_?NumericQ] := NIntegrate[BesselJ[m, m v Sin[th]]^2 Sin[th], {th, 0, Pi},
    WorkingPrecision -> 50, PrecisionGoal -> 35];

check["the Fourier coefficient of a charge on a circle is J_m",
    Module[{vv = 3/10, th = 7/10, m = 3, tp, t, field, cm},
        (* the field against the observer's time, by the retarded time's
           equation solved numerically *)
        field[tt_?NumericQ] := Module[{t0},
            t0 = tp /. FindRoot[tp - vv Sin[th] Cos[tp] == tt, {tp, tt},
                WorkingPrecision -> 40];
            1/(Sqrt[1 - vv^2]^(-1) (1 + vv Sin[th] Sin[t0]))];
        cm = NIntegrate[field[t] Exp[I m t], {t, 0, 2 Pi},
            WorkingPrecision -> 30, PrecisionGoal -> 20]/(2 Pi);
        Abs[Abs[cm] - Sqrt[1 - vv^2] Abs[BesselJ[m, m vv Sin[th]]]] < 10^-18]];

(* I_m in closed form: ∫₀^π J_m(z sin θ)² sin θ dθ = (1/z) ∫₀^{2z} J_{2m},
   and the series of J_{2m} integrated term by term. *)
fluxCoefficient[m_, k_] := 2 (-1)^k m^(2 m + 2 k)/(k! (2 m + k)! (2 m + 2 k + 1));

check["I_m is (1/mv) ∫₀^{2mv} J_{2m}",
    And @@ Table[Abs[Ij[m, 3/10] - NIntegrate[BesselJ[2 m, t], {t, 0, 2 m 3/10},
        WorkingPrecision -> 50, PrecisionGoal -> 35]/(m 3/10)] < 10^-30, {m, 1, 4}]];
check["I_m's series has the coefficients c_{mk}",
    And @@ Table[zeroQ[Normal[Series[Integrate[Normal[Series[BesselJ[2 m, t],
        {t, 0, 2 m + 12}]], {t, 0, 2 m v}]/(m v), {v, 0, 2 m + 8}]] -
        Sum[fluxCoefficient[m, k] v^(2 m + 2 k), {k, 0, 4}]], {m, 1, 3}]];
check["the series sums to I_m",
    And @@ Table[Abs[Ij[m, 3/10] - Sum[fluxCoefficient[m, k] (3/10)^(2 m + 2 k),
        {k, 0, 40}]] < 10^-30, {m, 1, 4}]];

(* F/(Ω²/4π): the sum (1 - v²) Σ m² (Q₁ + (-1)^m Q₂)² I_m. *)
fluxSum[q1_, q2_, vv_, mmax_, kmax_] := (1 - vv^2) Sum[m^2 (q1 + (-1)^m q2)^2 *
    Sum[fluxCoefficient[m, k] vv^(2 m + 2 k), {k, 0, kmax}], {m, 1, mmax}];

check["one charge radiates γ⁴Q²a²/12π (CODE.md, \"The flux\")",
    And @@ Table[Abs[fluxSum[1, 0, vv, 60, 60]/(vv^2/3) - 1/(1 - vv^2)^2] < 10^-40,
        {vv, {1/5, 1/3}}]];
check["the dipole is the leading order: Q²a²/3π for opposite charges",
    zeroQ[Normal[Series[fluxSum[1, -1, v, 2, 2], {v, 0, 2}]] - 4 v^2/3]];
check["two opposite charges radiate 1 - 6v²/5 + 281v⁴/35 of the dipole's",
    zeroQ[Normal[Series[fluxSum[1, -1, v, 4, 6]/(4 v^2/3), {v, 0, 4}]] -
        (1 - 6 v^2/5 + 281 v^4/35)]];
check["at v = 0.2 they radiate 0.9640 of the dipole's (CODE.md, \"Diagnostics\")",
    Abs[fluxSum[1, -1, 1/5, 60, 60]/(4 (1/5)^2/3) - 0.96395750645838311132] < 10^-18];

(* The circular orbits.

   The orbital energy of `orbit_diagnostics` is that of the Lagrangian

       L = -M/γ₁ - M/γ₂ + K/d - (κ/d) V + κ L₄,
       V = ½(v₁² + v₂²) - ½(v₁⋅v₂ - (n⋅v₁)(n⋅v₂)),

   exact in the kinetic terms and Newton's force, and to O(κv⁴) in the
   scalar interaction: L₄ is `_lagrangian4` of `src/diagnostics.jl`, which
   holds the accelerations. In the centre-of-mass frame of equal masses,
   v₁ = -v₂ = w/2 with w the relative velocity: w² = ḋ² + d²φ̇² and
   V = 3w²/8 - ḋ²/8. L₄ in the polar coordinates d, φ holds d̈ (ddd) and
   φ̈ (phdd) besides. *)

w2 = dd^2 + d^2 phd^2;
lag2 = -2 M Sqrt[1 - w2/4] + K/d - (kappa/d) (3 w2/8 - dd^2/8);

lagrangian4[p1_, v1_, a1_, p2_, v2_, a2_] := Module[
    {rv = p1 - p2, r, n, nv1, nv2, na1, na2, v1s, v2s, v12, u1, u2},
    r = Sqrt[rv . rv]; n = rv/r;
    nv1 = n . v1; nv2 = n . v2; na1 = n . a1; na2 = n . a2;
    v1s = v1 . v1; v2s = v2 . v2; v12 = v1 . v2;
    u1 = v1s - nv1^2; u2 = v2s - nv2^2;
    -(v1s - v2s)^2/(8 r) - (v1s + v2s) (v12 - nv1 nv2)/(4 r) -
        nv2 (v1 . a1)/2 + nv1 (v2 . a2)/2 +
        (na1 u2 - na2 u1 - r na1 na2 - r (a1 . a2) - 2 nv1 (v1 . a2) +
            2 nv2 (v2 . a1) + (u1 u2 + 2 v12^2 - 4 nv1 nv2 v12 +
            2 nv1^2 nv2^2)/r)/8];
lag4 = Module[{p1, v1, a1},
    p1 = (rr[t]/2) {Cos[ph[t]], Sin[ph[t]], 0};
    v1 = D[p1, t]; a1 = D[v1, t];
    Simplify[lagrangian4[p1, v1, a1, -p1, -v1, -a1] /.
        {rr''[t] -> ddd, rr'[t] -> dd, rr[t] -> d, ph''[t] -> phdd, ph'[t] -> phd},
        d > 0]];
lag = lag2 + kappa lag4;
onCircle = {dd -> 0, ddd -> 0, phdd -> 0};
check["L₄ on a circle is 11d³φ̇⁴/128",
    zeroQ[(lag4 /. onCircle) - 11 d^3 phd^4/128]];
check["V is the diagnostics' V for v₁ = -v₂ = w/2",
    Module[{w = {w1, w2c, 0}, n = {1, 0, 0}, v1, v2},
        v1 = w/2; v2 = -w/2;
        zeroQ[(v1 . v1 + v2 . v2)/2 - (v1 . v2 - (n . v1) (n . v2))/2 -
            (3 (w . w)/8 - (n . w)^2/8)]]];

(* On a circle every partial derivative of L is constant, so the radial
   equation of the higher-order Lagrangian, ∂L/∂d - d/dt ∂L/∂ḋ +
   d²/dt² ∂L/∂d̈ = 0, is ∂L/∂d = 0, and its energy,
   Σ q̇(∂L/∂q̇ - d/dt ∂L/∂q̈) + q̈ ∂L/∂q̈ - L, is φ̇ ∂L/∂φ̇ - L. *)
lagCircle = lag /. onCircle;
circularSeparation = (K + 3 kappa x/2 - 33 kappa x^2/8) s/(2 M x);
toX = {v -> Sqrt[x]};
check["d(x) is the circular orbit: ∂L/∂d = 0 at φ̇ = 2v/d",
    zeroQ[(D[lagCircle, d] /. phd -> 2 v/d /. d -> circularSeparation /.
        s -> Sqrt[1 - x]) /. x -> v^2]];

energyOf = (phd D[lagCircle, phd] - lagCircle - 2 M) /. phd -> 2 v/d;
circularEnergy = 2 M (s - 1);
check["E on the circle is the diagnostics' 2M(γ - 1) - K/d - (κ/d)(3v²/2 - 33v⁴/8)",
    zeroQ[energyOf - (2 M (1/Sqrt[1 - v^2] - 1) - K/d -
        kappa (3 v^2/2 - 33 v^4/8)/d)]];
check["E on the circular orbits is 2M(1/γ - 1)",
    zeroQ[(energyOf /. d -> circularSeparation /. s -> Sqrt[1 - x] /. v -> Sqrt[x]) -
        (circularEnergy /. s -> Sqrt[1 - x])]];

(* dE/dd = (dE/dx)/(dd/dx), written back in x and s. *)
toS = {Power[1 - x, p_] :> s^(2 p)};
circularEnergySlope = Together[D[circularEnergy /. s -> Sqrt[1 - x], x]/
    D[circularSeparation /. s -> Sqrt[1 - x], x]] /. toS;
check["dE/dd is the derivative along the circular orbits",
    zeroQ[(circularEnergySlope /. s -> Sqrt[1 - x]) -
        (D[circularEnergy /. s -> Sqrt[1 - x], x]/
         D[circularSeparation /. s -> Sqrt[1 - x], x])]];
check["dE/dd is K/2d² at leading order",
    zeroQ[Normal[Series[(circularEnergySlope /. s -> Sqrt[1 - x]) /
        (K/(2 (circularSeparation /. s -> Sqrt[1 - x])^2)) /. kappa -> 0, {x, 0, 0}]] - 1]];

(* ḋ against the leading order -Δq² K/(6πd²), Δq = (Q₁ - Q₂)/M, for
   opposite charges, as a series in v at fixed κ/K = eps. *)
ddotRatio = Module[{dsep = circularSeparation /. s -> Sqrt[1 - v^2] /. x -> v^2, flux},
    flux = Q^2 (2 v/dsep)^2/Pi fluxSum[1, -1, v, 4, 6]/4;
    (-flux/(circularEnergySlope /. s -> Sqrt[1 - v^2] /. x -> v^2)) /
        (-(2 Q/M)^2 K/(6 Pi dsep^2))];
check["ḋ is 1 - 17v²/10 + (302/35 + 39κ/8K)v⁴ of the leading order",
    zeroQ[Normal[Series[ddotRatio /. kappa -> eps K, {v, 0, 4}]] -
        (1 - 17 v^2/10 + (302/35 + 39 eps/8) v^4)]];

(* The radial frequency, of the Lagrangian to O(κv²): L₄'s part of it,
   O(κv⁴/K), is below 10⁻⁵ of Ω_r for M7's binary, and a fit at Ω_r over
   five orbits does not see it. About a circular orbit at fixed angular
   momentum J = ∂L/∂φ̇, δJ = 0 gives δφ̇ = -(L_{dφ̇}/L_{φ̇φ̇}) δd, and the
   radial equation d/dt ∂L/∂ḋ = ∂L/∂d to first order
   L_{ḋḋ} δd̈ = (L_{dd} - L_{dφ̇}²/L_{φ̇φ̇}) δd. *)
separation2 = (K + 3 kappa x/2) s/(2 M x);
wr2 = -(D[lag2, d, d] - D[lag2, d, phd]^2/D[lag2, phd, phd])/D[lag2, dd, dd] /. dd -> 0;
radialRatio2 = (1 - x) (2 K + 3 kappa x)^2/
    ((2 K - kappa x) (2 K - 3 kappa x + 6 kappa x^2));
check["(Ω_r/Ω)² on the circular orbits",
    zeroQ[(wr2/phd^2 /. phd -> 2 v/d /. d -> separation2 /. s -> Sqrt[1 - x] /.
        v -> Sqrt[x]) - radialRatio2]];
check["without the scalar interaction Ω_r = Ω/γ",
    zeroQ[(radialRatio2 /. kappa -> 0) - (1 - x)]];
check["at M6b's binary Ω_r/Ω = 0.97931",
    Module[{vals = {M -> 1, K -> 0.08164, kappa -> -0.005/(4 Pi)}, xs},
        xs = x /. FindRoot[(circularSeparation /. s -> Sqrt[1 - x] /. vals) == 0.9988,
            {x, 0.04}];
        Abs[Sqrt[radialRatio2 /. vals /. x -> xs] - 0.97931] < 10^-5]];
