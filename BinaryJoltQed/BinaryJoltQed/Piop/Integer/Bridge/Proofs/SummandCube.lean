import BinaryJoltQed.Piop.Integer.Bridge.Proofs.VertexReads

/-!
# The cube sum of the record summand

The record member of the pointer certificate sums, over the record cube, the weighted digit
product plus the equality-weighted pointer residual (`eval_recordSummand_vertex`). Exchanging the
record and source sums turns the first part into the record input claim at the true pushed sums
and the true live count, and the second part is the residual read at the certificate point.
No certified pointer is assumed, so the residual part is kept. The joint record and read
challenge and the M record reduction both start from this identity.

## Main statements

* `cubeSum_recordSummand_eq_claim_add_residual`: the cube sum of the record summand is the record
  input claim at the true sums plus the residual at the certificate point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open MvPolynomial Hosted
open Verifier.Transcript (F128)
open Interactive (OracleBundle)

variable {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
  (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
  (bits : Fin wordBits → F128) (cycles : Fin view.logT → F128)
  (draws : Fin (pointerDrawCount view certificate) → F128) (data : O.Data)

/-- **The cube sum of the record summand**: the record input claim
$\sum_j c_j \sum_i \Omega_j(i, r_{\mathrm{bit}}) \prod_u D_u(i) + \beta \sum_{i < \mathit{live}}
\prod_u D_u(i)$ at the true pushed sums and the true live count, plus the residual sum
$\sum_i \mathrm{eq}(\tau, i)\,\mathrm{res}_\mu(i)$, with every digit product read at the cycle
point. No certified pointer is assumed: the residual sum is kept. Rust forms the summand in
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:345-366`. -/
theorem cubeSum_recordSummand_eq_claim_add_residual :
    cubeSum (recordSummand view certificate weights bits cycles draws data) =
      recordInputClaim draws
          (fun j => ∑ i, weightAtBit (weights j) bits i * digitProduct certificate data cycles i)
          (∑ i : Fin (2 ^ view.logRecords),
            if i.val < view.live then digitProduct certificate data cycles i else 0) +
        multilinearAt (certificatePoint draws)
          (pointerResidual certificate data cycles (mirrorCoefficients draws)) := by
  rw [cubeSum_eq_sum, recordInputClaim]
  simp only [eval_recordSummand_vertex, recordWeightTable, add_mul, Finset.sum_add_distrib,
    Finset.sum_mul, Finset.mul_sum, mul_assoc, multilinearAt]
  rw [Finset.sum_comm]
  simp only [ite_mul, one_mul, zero_mul, mul_ite, mul_zero]

end BinaryJoltQed.Piop.Integer.Bridge
