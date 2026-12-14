// SPDX-License-Identifier: BSD-3-Clause
// Shared by production initialization/reuse and mathematical GPU oracles.
float lfCategoricalCorrection(uint members, float anchorProbability)
{
    return 1.f / (float(members) * anchorProbability);
}
float lfAnchorForwardMIS(float sourceTarget, float destinationTargetTimesJacobian, uint members)
{
    float denominator = sourceTarget + destinationTargetTimesJacobian / max(float(members) - 1.f, 1.f);
    return denominator > 0.f ? sourceTarget / denominator : 0.f;
}
float lfAnchorReverseCompensation(float centralTarget, float reverseTargetTimesJacobian, uint members)
{
    float denominator = reverseTargetTimesJacobian + centralTarget / max(float(members) - 1.f, 1.f);
    return 1.f - (denominator > 0.f ? reverseTargetTimesJacobian / denominator : 0.f);
}

// Final expansion consumes an already-normalized RGB reservoir. Its confidence
// (M) is not another divisor. Identity compensation covers unsupported shifts.
float lfFinalAnchorCoefficient(float sourceTarget, float destinationTargetTimesJacobian,
    float reverseCompensation, uint members, float anchorProbability, bool identity)
{
    float mis = identity ? 1.f + reverseCompensation :
        lfAnchorForwardMIS(sourceTarget, destinationTargetTimesJacobian, members);
    return mis * lfCategoricalCorrection(members, anchorProbability);
}

float lfPairForwardMIS(float sourceTarget, float destinationTargetTimesJacobian, uint proposals)
{
    float denominator = sourceTarget + destinationTargetTimesJacobian / float(proposals);
    return denominator > 0.f ? sourceTarget / denominator : 0.f;
}
float lfPairReverseCompensation(float centralTarget, float reverseTargetTimesJacobian, uint proposals)
{
    float central = centralTarget / float(proposals);
    float denominator = central + reverseTargetTimesJacobian;
    return denominator > 0.f ? central / denominator : 1.f;
}

// Conditional RGB contribution of one candidate in the final reservoir draw.
// Use the exact scalar merge weight (including MIS, Jacobian and correction),
// with PathReservoir::merge's non-finite-weight handling. The caller divides
// the complete sum by its proposal count + canonical slot, never by M.
float3 lfDecoupledContribution(float3 integrand, float target, float selectionWeight)
{
    selectionWeight = (isnan(selectionWeight) || isinf(selectionWeight)) ? 0.f : selectionWeight;
    return selectionWeight > 0.f && target > 0.f ? (integrand / target) * selectionWeight : float3(0.f);
}
