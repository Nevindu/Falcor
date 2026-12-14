// SPDX-License-Identifier: BSD-3-Clause
// Preserve exact event counts while sharing one atomic across active lanes.
// byteOffset must be uniform at each call (forward/reverse use separate calls).
void lfCountWave(RWByteAddressBuffer statistics, uint byteOffset, uint count)
{
    uint sum = WaveActiveSum(count);
    if (WaveIsFirstLane() && sum != 0)
    {
        uint ignored;
        statistics.InterlockedAdd(byteOffset, sum, ignored);
    }
}
